import argparse
import gzip
import hashlib
import io
import tarfile
from concurrent.futures import ProcessPoolExecutor
from itertools import batched
from pathlib import Path

import biotite.structure as structure
import numpy as np
import pandas as pd
from Bio.SeqUtils import seq1
from biotite.structure.io.pdb import PDBFile
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / 'train/sites_pred/data'
STRUCTURE_TABLE = ROOT / 'data_preprocess/cys_embedding/cys_structure_features.tsv'
ARCHIVE = ROOT / '.environment_check/UP000005640_9606_HUMAN_v6.tar'
STATES = {'a': 'helix', 'b': 'strand', 'c': 'coil'}
GEOMETRY_COLUMNS = ['local_plddt_mean_9']
for state in STATES.values():
    GEOMETRY_COLUMNS.extend([f'psea_cys_{state}', f'psea_fraction_{state}_9'])
for radius in (6, 10):
    GEOMETRY_COLUMNS.extend([f'sg_other_heavy_count_{radius}a', f'sg_directionality_{radius}a'])


def read_inputs(paths, structure_table):
    sites = pd.concat([pd.read_csv(path, sep='\t', usecols=['site_id', 'sequence_id'])
                       for path in paths], ignore_index=True)
    columns = ['site_id', 'structure_model', 'structure_sha256', 'structure_status',
               'uniprot_thiol_annotation', 'af_plddt']
    table = pd.read_csv(structure_table, sep='\t', usecols=columns)
    sites = sites.merge(table, on='site_id', how='left', validate='one_to_one')
    if sites[['structure_status', 'uniprot_thiol_annotation']].isna().any().any():
        raise ValueError('IDA 位点缺少结构计算状态或注释状态')
    sites['position'] = sites.site_id.str.rsplit('_C', n=1).str[-1].astype(int)
    if not sites.site_id.eq(sites.sequence_id + '_C' + sites.position.astype(str)).all():
        raise ValueError('IDA 位点编号与序列编号不匹配')
    sequence = pd.read_csv(ROOT / 'uniprot_data/protein_sequences.tsv', sep='\t',
                           usecols=['sequence_id', 'sequence']).set_index('sequence_id').sequence
    return sites, sequence


def structure_jobs(archive, sites, sequence):
    mapped = sites[sites.structure_status.eq('mapped')]
    targets = {f'{model}.pdb.gz': group for model, group in mapped.groupby('structure_model')}
    for member in archive:
        if member.name not in targets:
            continue
        group = targets.pop(member.name)
        accession, = group.sequence_id.unique()
        digest, = group.structure_sha256.unique()
        rows = list(group[['site_id', 'position', 'af_plddt']].itertuples(index=False, name=None))
        yield archive.extractfile(member).read(), digest, sequence.at[accession], rows
    if targets:
        raise ValueError(f'归档缺少 {len(targets)} 个已映射结构')


def compute_structure(job):
    compressed, digest, reference, targets = job
    if hashlib.sha256(compressed).hexdigest() != digest:
        raise ValueError(f'结构校验和不一致：{targets[0][0]}')
    pdb = PDBFile.read(io.StringIO(gzip.decompress(compressed).decode('ascii')))
    atoms = pdb.get_structure(model=1, extra_fields=['b_factor'])
    if len(np.unique(atoms.chain_id)) != 1:
        raise ValueError('预期 AlphaFold 单链结构')
    atoms = atoms[~np.isin(atoms.element, ['H', 'D'])]
    starts = structure.get_residue_starts(atoms)
    residue_index = np.repeat(np.arange(len(starts)), np.diff(np.append(starts, len(atoms))))
    observed = seq1(''.join(atoms.res_name[starts]), custom_map={'SEC': 'U', 'PYL': 'O'})
    offset = reference.find(observed)
    if offset < 0 or reference.find(observed, offset + 1) >= 0:
        raise ValueError(f'结构序列无法与参考序列唯一匹配：{targets[0][0]}')
    ca = atoms[atoms.atom_name == 'CA']
    if len(ca) != len(starts) or not np.array_equal(ca.res_id, atoms.res_id[starts]):
        raise ValueError(f'残基缺少唯一有序的 Cα：{targets[0][0]}')
    states = structure.annotate_sse(ca)
    coords = atoms.coord.astype(float)
    heavy_atoms = cKDTree(coords)
    results = []
    for site, position, expected_plddt in targets:
        index = position - offset - 1
        if not 0 <= index < len(starts) or observed[index] != 'C':
            raise ValueError(f'目标位点无法映射到结构 Cys：{site}')
        if not np.isclose(ca.b_factor[index], expected_plddt, atol=0.005):
            raise ValueError(f'Cα 置信度与现有结构特征不一致：{site}')
        sulfur, = coords[(residue_index == index) & (atoms.atom_name == 'SG')]
        window = slice(max(index - 4, 0), index + 5)
        local = states[window]
        local = local[local != '']
        row = {'site_id': site, 'local_plddt_mean_9': ca.b_factor[window].mean()}
        if states[index] not in STATES or len(local) == 0:
            raise ValueError(f'已映射 Cys 缺少 P-SEA 分类：{site}')
        for code, name in STATES.items():
            row[f'psea_cys_{name}'] = int(states[index] == code)
            row[f'psea_fraction_{name}_9'] = np.mean(local == code)
        for radius in (6, 10):
            nearby = np.array(heavy_atoms.query_ball_point(sulfur, radius), dtype=int)
            others = nearby[residue_index[nearby] != index]
            vectors = coords[others] - sulfur
            row[f'sg_other_heavy_count_{radius}a'] = len(others)
            # 单位向量均值的模描述周围原子分布的方向性，空邻域没有可定义的方向。
            value = np.nan
            if len(others):
                length = np.linalg.norm(vectors, axis=1)
                if (length == 0).any():
                    raise ValueError(f'其他残基与 SG 坐标重合：{site}')
                value = np.linalg.norm((vectors / length[:, None]).mean(axis=0))
            row[f'sg_directionality_{radius}a'] = value
        results.append(row)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--site-tables', nargs='+', type=Path,
                        default=[DATA / 'training_data/IDA_train.tsv', DATA / 'test_data/IDA_test.tsv'],
                        help='含 site_id 与 sequence_id 的候选位点 TSV，每个位点仅出现一次')
    parser.add_argument('--structure-table', type=Path, default=STRUCTURE_TABLE)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--archive', type=Path, default=ARCHIVE)
    parser.add_argument('--output', type=Path, default=DATA / 'ida_context/site_context.tsv')
    args = parser.parse_args()
    sites, sequences = read_inputs(args.site_tables, args.structure_table)
    features = []
    with tarfile.open(args.archive, 'r:') as archive, ProcessPoolExecutor(args.workers) as pool:
        batches = batched(structure_jobs(archive, sites, sequences), 96)
        for index, jobs in enumerate(batches, 1):
            for rows in pool.map(compute_structure, jobs):
                features.extend(rows)
            if index % 5 == 0:
                print(f'已处理 {len(features)} 个结构位点', flush=True)
    mapped = sites.structure_status.eq('mapped')
    if len(features) != mapped.sum():
        raise ValueError('结构计算位点数与映射记录不一致')
    geometry = pd.DataFrame(features, columns=['site_id', *GEOMETRY_COLUMNS])
    result = sites[['site_id']].merge(geometry, on='site_id', how='left', validate='one_to_one')
    annotation = sites.uniprot_thiol_annotation
    # 0 表示匹配的 UniProt 条目没有对应注释，查不到条目或序列时保留缺失。
    for label, token in [('disulfide', 'disulfide'), ('metal', 'metal:')]:
        flag = annotation.str.contains(token, regex=False).astype(float)
        result[f'uniprot_{label}_annotated'] = flag.mask(annotation.eq('annotation_unavailable'))
    if not result.site_id.equals(sites.site_id) or result.isin([np.inf, -np.inf]).any().any():
        raise ValueError('特征表包含无穷值或位点顺序不一致')
    args.output.parent.mkdir(exist_ok=True, parents=True)
    staged = args.output.with_suffix('.tsv.part')
    result.to_csv(staged, index=False, sep='\t', na_rep='NA', float_format='%.8g')
    staged.replace(args.output)
    print(f'生成 {len(result)} 个位点的特征，{mapped.sum()} 个有匹配结构', flush=True)


if __name__ == '__main__':
    main()
