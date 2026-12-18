import argparse
from pathlib import Path

from train.sites_pred.core25 import MODEL, SHA256, load_weights, predict


def main():
    parser = argparse.ArgumentParser(description="CysResponse | CorePlus25 Consensus2")
    parser.add_argument("--metabolite", choices=list(SHA256), help="Select one metabolite")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--sites", type=Path, help="Single-column site_id TSV")
    source.add_argument("--input", type=Path, help="Precomputed feature TSV")
    source.add_argument("--check", action="store_true", help="Verify model weights and configuration")
    refs = parser.add_mutually_exclusive_group()
    refs.add_argument("--reference-dir", type=Path, help="Offline reference directory")
    refs.add_argument("--cache-dir", type=Path, help="Download cache (default: work/cache)")
    parser.add_argument("--output", type=Path, help="New prediction TSV")
    args = parser.parse_args()
    if not args.sites and (args.reference_dir or args.cache_dir):
        parser.error("Reference options require --sites")
    if args.check:
        if args.output:
            parser.error("--check cannot be combined with --output")
        for task in ([args.metabolite] if args.metabolite else SHA256):
            load_weights(task)
            print(f"OK {task}.npz")
        return
    if not args.output:
        parser.error("Missing --output")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    data = args.input
    if args.sites:
        from data_preprocess.src.site_features import build_features

        try:
            data = build_features(args.sites, args.reference_dir, args.cache_dir or Path("work/cache"))
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
    results = predict(data, args.metabolite)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, sep="\t", index=False, mode="x")
    print(f"{len(results)} predictions -> {args.output}")


if __name__ == "__main__":
    main()
