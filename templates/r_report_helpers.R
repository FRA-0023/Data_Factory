# R Reporting Helpers for Data Factory OS (R Markdown & Quarto)
# Consumes deterministic JSON outputs produced by worker/factory_cli.py
# so calculation logic never duplicates Python econometric routines.

suppressPackageStartupMessages({
  library(jsonlite)
  library(ggplot2)
})

source_factory_graphics <- function() {
  candidates <- c(
    file.path("worker", "charts", "r_ggplot_invariants.R"),
    file.path("..", "worker", "charts", "r_ggplot_invariants.R"),
    file.path("..", "..", "worker", "charts", "r_ggplot_invariants.R")
  )
  found <- Filter(file.exists, candidates)
  if (length(found) == 0) {
    stop("Unable to locate worker/charts/r_ggplot_invariants.R from current working directory.")
  }
  source(found[[1]], local = FALSE)
  invisible(found[[1]])
}

source_factory_graphics()

load_factory_dossier <- function(dossier_path) {
  if (!file.exists(dossier_path)) {
    stop(paste("Dossier JSON not found:", dossier_path))
  }
  jsonlite::fromJSON(dossier_path, simplifyVector = FALSE)
}

extract_kpi_table <- function(dossier, lang = "en") {
  kpis <- dossier$kpis
  if (is.null(kpis) || length(kpis) == 0) {
    return(data.frame(
      Metric = character(0),
      Value = character(0),
      Context = character(0),
      stringsAsFactors = FALSE
    ))
  }
  df <- data.frame(
    Metric = vapply(kpis, function(k) as.character(k$label %||% ""), character(1)),
    Value = vapply(kpis, function(k) as.character(k$value %||% ""), character(1)),
    Context = vapply(kpis, function(k) as.character(k$sub %||% ""), character(1)),
    stringsAsFactors = FALSE
  )
  if (tolower(lang) == "it") {
    names(df) <- c("Indicatore", "Valore", "Contesto")
  }
  return(df)
}

read_attrition_ledger <- function(attrition_path, lang = "en") {
  if (is.null(attrition_path) || !nzchar(attrition_path) || !file.exists(attrition_path)) {
    return(NULL)
  }
  raw_df <- utils::read.csv(attrition_path, stringsAsFactors = FALSE)
  if ("observations" %in% names(raw_df)) {
    raw_df$observations <- format_counts_locale(raw_df$observations, lang = lang)
  }
  if ("dropped" %in% names(raw_df)) {
    raw_df$dropped <- format_counts_locale(raw_df$dropped, lang = lang)
  }
  if ("retention_rate_pct" %in% names(raw_df)) {
    raw_df$retention_rate_pct <- format_metric_locale(raw_df$retention_rate_pct, decimals = 1, unit = "%", lang = lang)
  }
  if (ncol(raw_df) > 6) {
    raw_df <- raw_df[, 1:6, drop = FALSE]
  }
  return(raw_df)
}

extract_univariate_table <- function(dossier, lang = "en", max_rows = 12) {
  stats <- dossier$univariate_stats
  if (is.null(stats) || length(stats) == 0) {
    return(NULL)
  }
  stats <- stats[seq_len(min(length(stats), max_rows))]
  df <- data.frame(
    Variable = vapply(stats, function(s) as.character(s$label %||% s$column %||% ""), character(1)),
    N = format_counts_locale(vapply(stats, function(s) as.numeric(s$n %||% 0), numeric(1)), lang = lang),
    Median = vapply(stats, function(s) format_metric_locale(as.numeric(s$median %||% 0), decimals = 2, lang = lang), character(1)),
    Mean = vapply(stats, function(s) format_metric_locale(as.numeric(s$mean %||% 0), decimals = 2, lang = lang), character(1)),
    IQR = vapply(stats, function(s) format_metric_locale(as.numeric(s$iqr %||% 0), decimals = 2, lang = lang), character(1)),
    Skewness = vapply(stats, function(s) format_metric_locale(as.numeric(s$skewness %||% 0), decimals = 2, lang = lang), character(1)),
    stringsAsFactors = FALSE
  )
  if (tolower(lang) == "it") {
    names(df) <- c("Variabile", "N", "Mediana", "Media", "IQR", "Asimmetria")
  }
  return(df)
}

plot_univariate_skewness_r <- function(dossier, lang = "en") {
  stats <- dossier$univariate_stats
  if (is.null(stats) || length(stats) == 0) {
    return(NULL)
  }
  df_plot <- data.frame(
    Variable = vapply(stats, function(s) as.character(s$label %||% s$column %||% ""), character(1)),
    Skewness = vapply(stats, function(s) as.numeric(s$skewness %||% 0), numeric(1)),
    stringsAsFactors = FALSE
  )
  df_plot <- df_plot[order(abs(df_plot$Skewness), decreasing = TRUE), , drop = FALSE]
  df_plot <- df_plot[seq_len(min(nrow(df_plot), 10)), , drop = FALSE]
  df_plot$Variable <- order_categories_by_table(df_plot$Variable)
  df_plot$Severity <- ifelse(abs(df_plot$Skewness) >= 2.0, "High Skew (|S| >= 2)", "Moderate / Symmetric")

  title_txt <- if (tolower(lang) == "it") {
    "Asimmetria Distributiva delle Metriche Chiave"
  } else {
    "Distributional Skewness Across Core Quantitative Variables"
  }
  sub_txt <- if (tolower(lang) == "it") {
    "Coefficiente di Fisher-Pearson; valori oltre soglia critica richiedono mediana o trasformazione"
  } else {
    "Fisher-Pearson skewness coefficient; values above threshold favor median anchoring"
  }
  y_lbl <- if (tolower(lang) == "it") "Variabile Analizzata" else "Analyzed Variable"
  x_lbl <- if (tolower(lang) == "it") "Coefficiente di Asimmetria" else "Skewness Coefficient"

  ggplot(df_plot, aes(x = Skewness, y = Variable, fill = Severity)) +
    geom_col(width = 0.62) +
    geom_vline(xintercept = 0, color = COL_EXECUTIVE_DARK, linewidth = 0.5) +
    scale_fill_manual(values = c(
      "High Skew (|S| >= 2)" = COL_EXECUTIVE_CRIMSON,
      "Moderate / Symmetric" = COL_EXECUTIVE_NAVY
    )) +
    labs(title = title_txt, subtitle = sub_txt, x = x_lbl, y = y_lbl) +
    theme_executive_factory()
}

render_booktabs_table <- function(df, caption = "", note = NULL, align = NULL) {
  if (is.null(df) || nrow(df) == 0) {
    return(invisible(NULL))
  }
  if (ncol(df) > 6) {
    df <- df[, 1:6, drop = FALSE]
  }
  if (is.null(align)) {
    align <- paste0("l", paste(rep("r", max(ncol(df) - 1, 0)), collapse = ""))
  }
  is_latex <- knitr::is_latex_output()
  fmt <- if (is_latex) "latex" else "html"
  tbl <- knitr::kable(
    df,
    format = fmt,
    booktabs = TRUE,
    caption = caption,
    align = align,
    row.names = FALSE
  )
  if (requireNamespace("kableExtra", quietly = TRUE)) {
    if (is_latex) {
      tbl <- kableExtra::kable_styling(
        tbl,
        latex_options = c("hold_position", "striped"),
        stripe_color = "gray!6",
        font_size = 9
      )
    } else {
      tbl <- kableExtra::kable_styling(
        tbl,
        bootstrap_options = c("striped", "hover", "condensed"),
        full_width = TRUE,
        font_size = 11
      )
    }
    if (!is.null(note) && nzchar(note)) {
      tbl <- kableExtra::footnote(tbl, general = note, general_title = "", threeparttable = TRUE)
    }
  }
  return(tbl)
}

`%||%` <- function(x, y) if (is.null(x) || length(x) == 0) y else x
