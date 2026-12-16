library(limma)
source("data_preprocess/src/abpp_event_type.R")

# 从项目根目录运行 Rscript data_preprocess/src/calculate_bridged_log2fc.R。
root <- "data_preprocess/exp_ctrl_group"
output_dir <- file.path(root, "log2fc_data")
read_text <- function(path) {
    read.delim(path, colClasses = "character", check.names = FALSE, na.strings = NULL)
}
signal <- read_text("data_preprocess/cys_run_signal/site_run_normalised_sum.tsv")
annotation <- read_text(file.path(root, "raw_data", "IDA.tsv"))[c("site_id", "gene_symbol")]
meta <- read.delim("meta_data/run_experimental_batches.tsv")
stopifnot(!anyDuplicated(signal$site_id), !anyDuplicated(annotation$site_id),
          setequal(signal$site_id, annotation$site_id), !anyDuplicated(meta$run),
          setequal(names(signal)[-1], meta$run))
annotation <- annotation[match(signal$site_id, annotation$site_id), ]

runs <- function(batch, name) {
    rows <- meta[meta$experimental_batch == batch & meta$treatment == name, ]
    rows <- rows[order(rows$repeat_from_run_name), ]
    stopifnot(identical(rows$repeat_from_run_name, 1:3),
              all(rows$condition == if (name == "Ctrl") "Ctrl" else "Exp"))
    rows$run
}

calculate_batch <- function(batch, reference, bridge) {
    targets <- setdiff(unique(meta$treatment[meta$experimental_batch == batch]), bridge)
    stopifnot(length(targets) > 0, !("Ctrl" %in% targets))
    ctrl <- runs(reference, "Ctrl")
    local_bridge <- runs(batch, bridge)
    reference_bridge <- runs(reference, bridge)
    for (target in targets) {
        exp_runs <- runs(batch, target)
        arms <- list(ctrl = ctrl, exp = exp_runs, local = local_bridge, ref = reference_bridge)
        run_ids <- unlist(arms, use.names = FALSE)
        stopifnot(!anyDuplicated(run_ids))
        raw <- signal[run_ids]
        values <- raw
        values[values == "NA"] <- NA_character_
        y <- as.matrix(data.frame(lapply(values, as.numeric), check.names = FALSE))
        stopifnot(all(is.na(y) == is.na(values)), all(is.na(y) | (is.finite(y) & y >= 0)))
        y[which(y == 0)] <- NA_real_
        y <- log2(y)
        n <- sapply(arms, function(cols) rowSums(!is.na(y[, cols, drop = FALSE])))
        means <- sapply(arms, function(cols) rowMeans(y[, cols, drop = FALSE], na.rm = TRUE))
        shift <- means[, "local"] - means[, "ref"]
        observed <- means[, "exp"] - means[, "ctrl"] - shift
        eligible <- rowSums(n >= 2) == 4L
        status <- rep("neither_positive", nrow(n))
        status[n[, "ctrl"] == 0 & n[, "exp"] > 0] <- "exp_only"
        status[n[, "ctrl"] == 1 & n[, "exp"] == 0] <- "ctrl_only_single"
        status[n[, "ctrl"] >= 2 & n[, "exp"] == 0] <- "ctrl_only_replicated"
        both <- n[, "ctrl"] > 0 & n[, "exp"] > 0
        status[both] <- "descriptive_only"
        status[both & (n[, "local"] < 2 | n[, "ref"] < 2)] <- "insufficient_bridge"
        status[eligible] <- "quantifiable"

        # 用全部实测重复拟合。Exp 系数对应 Exp - 本批桥接 + 参考批桥接 - 参考 Ctrl。
        design <- model.matrix(~ local_batch + treatment, data = data.frame(
            local_batch = rep(c(0, 1, 1, 0), each = 3),
            treatment = factor(rep(c("Ctrl", "Exp", "Bridge", "Bridge"), each = 3),
                               levels = c("Ctrl", "Bridge", "Exp"))))
        fit <- eBayes(lmFit(y[eligible, , drop = FALSE], design))
        effect <- fit$coefficients[, "treatmentExp"]
        p <- fit$p.value[, "treatmentExp"]
        stopifnot(all(abs(effect - observed[eligible]) < 1e-10),
                  all(is.finite(p) & p >= 0 & p <= 1))
        result <- cbind(annotation, raw[c(ctrl, exp_runs)])
        result$n_ctrl_positive <- n[, "ctrl"]
        result$n_exp_positive <- n[, "exp"]
        result$detection_status <- status
        result$observed_log2fc <- observed
        result$training_log2fc <- ifelse(eligible, observed, NA_real_)
        result$FDR <- result$raw_p <- result$log2fc <- NA_real_
        result$FDR[eligible] <- p.adjust(p, method = "BH")
        result$raw_p[eligible] <- p
        result$log2fc[eligible] <- effect
        result$event_type <- abpp_event_type(status, result$log2fc, result$FDR)
        result$experimental_batch <- batch
        result$reference_ctrl_batch <- reference
        result$bridge_metabolite <- bridge
        result$n_local_bridge_positive <- n[, "local"]
        result$n_reference_bridge_positive <- n[, "ref"]
        result$bridge_shift_log2 <- shift
        result <- cbind(result, raw[c(local_bridge, reference_bridge)])

        output <- file.path(output_dir, paste0(target, "_ctrl_log2fc.tsv"))
        staged <- tempfile(pattern = paste0(".", target, "-"), tmpdir = output_dir)
        write.table(result, staged, sep = "\t", quote = FALSE, row.names = FALSE, na = "NA")
        stopifnot(file.rename(staged, output))
        cat(target, sum(eligible), sum(result$event_type == "high_confidence_competition"), "\n")
    }
}

if (!dir.exists(output_dir)) dir.create(output_dir)
calculate_batch("group2", "group5", "5HTP")
calculate_batch("group4", "group1", "IDA")
