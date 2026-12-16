abpp_event_type <- function(status, log2fc, fdr) {
    tested <- status == "quantifiable"
    stopifnot(identical(!is.na(log2fc), tested), identical(!is.na(fdr), tested))
    direction <- ifelse(log2fc[tested] <= -1, "decrease",
                        ifelse(log2fc[tested] >= 1, "increase", "small_change"))
    significant <- c(decrease = "high_confidence_competition",
                     increase = "high_confidence_enhancement",
                     small_change = "significant_small_change")
    nonsignificant <- c(decrease = "decrease_q_above_threshold",
                        increase = "increase_q_above_threshold",
                        small_change = "small_change_q_above_threshold")
    status[tested] <- ifelse(fdr[tested] <= 0.05, significant[direction], nonsignificant[direction])
    status
}
