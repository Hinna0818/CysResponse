library(limma)
source("data_preprocess/src/abpp_event_type.R")

# 从项目根目录运行 Rscript data_preprocess/src/calculate_direct_log2fc.R。
root <- "data_preprocess/exp_ctrl_group"
output_dir <- file.path(root, "log2fc_data")
meta <- read.delim("meta_data/run_experimental_batches.tsv", stringsAsFactors = FALSE)
meta <- subset(meta, experimental_batch %in% c("group1", "group5"))
stopifnot(!anyDuplicated(meta$run))
inputs <- list.files(file.path(root, "raw_data"), pattern = "\\.tsv$", full.names = TRUE)
treatments <- sort(unique(meta$treatment[meta$condition == "Exp"]))
stopifnot(length(inputs) == 9L, setequal(basename(inputs), paste0(treatments, ".tsv")))
if (!dir.exists(output_dir)) dir.create(output_dir)
event_counts <- list()

for (path in inputs) {
    metabolite <- tools::file_path_sans_ext(basename(path))
    exp_meta <- subset(meta, condition == "Exp" & treatment == metabolite)
    batch <- unique(exp_meta$experimental_batch)
    stopifnot(length(batch) == 1L)
    ctrl <- meta$run[meta$experimental_batch == batch & meta$condition == "Ctrl"]
    exp_runs <- exp_meta$run
    stopifnot(length(ctrl) == 3L, length(exp_runs) == 3L)

    # 原始列按文本保留，单独转换拟合所需的强度。
    sites <- read.delim(path, check.names = FALSE, colClasses = "character",
                        na.strings = NULL)
    stopifnot(!anyDuplicated(sites$site_id))
    values <- sites[c(ctrl, exp_runs)]
    values[values == "NA"] <- NA_character_
    intensity <- as.matrix(data.frame(lapply(values, as.numeric)))
    stopifnot(all(is.na(intensity) == is.na(values)))
    stopifnot(all(is.na(intensity) | (is.finite(intensity) & intensity >= 0)))
    intensity[which(intensity == 0)] <- NA_real_
    n_ctrl <- rowSums(!is.na(intensity[, seq_along(ctrl), drop = FALSE]))
    n_exp <- rowSums(!is.na(intensity[, length(ctrl) + seq_along(exp_runs), drop = FALSE]))
    eligible <- n_ctrl >= 2 & n_exp >= 2
    stopifnot(all(n_ctrl == as.integer(sites$n_ctrl_positive)),
              all(n_exp == as.integer(sites$n_exp_positive)),
              all(eligible == (sites$detection_status == "quantifiable")))

    group <- factor(rep(c("Ctrl", "Exp"), each = 3), levels = c("Ctrl", "Exp"))
    fit <- eBayes(lmFit(log2(intensity[eligible, , drop = FALSE]), model.matrix(~ group)))
    effect <- fit$coefficients[, "groupExp"]
    raw_p <- fit$p.value[, "groupExp"]
    stopifnot(all(is.finite(raw_p) & raw_p >= 0 & raw_p <= 1),
              all(abs(effect - as.numeric(sites$training_log2fc[eligible])) < 1e-10))
    sites$log2fc <- sites$raw_p <- sites$FDR <- NA_real_
    sites$log2fc[eligible] <- effect
    sites$raw_p[eligible] <- raw_p
    sites$FDR[eligible] <- p.adjust(raw_p, method = "BH")

    # 可检验位点按效应大小与 BH 校正结果分类，其余位点沿用检测状态。
    sites$event_type <- abpp_event_type(sites$detection_status, sites$log2fc, sites$FDR)
    event_counts[[metabolite]] <- as.data.frame(table(event_type = sites$event_type))

    output <- file.path(output_dir, paste0(metabolite, "_ctrl_log2fc.tsv"))
    staged <- tempfile(pattern = paste0(".", metabolite, "-"), tmpdir = output_dir)
    write.table(sites, staged, sep = "\t", quote = FALSE, row.names = FALSE, na = "NA")
    stopifnot(file.rename(staged, output))
    cat(metabolite, nrow(sites), length(raw_p), sum(sites$FDR < 0.05, na.rm = TRUE), "\n")
}

counts <- do.call(rbind, Map(function(rows, name) transform(rows, metabolite = name),
                             event_counts, names(event_counts)))
summary_table <- as.data.frame.matrix(xtabs(Freq ~ metabolite + event_type, counts))
write.table(data.frame(metabolite = rownames(summary_table), summary_table),
            file.path(root, "event_counts.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
