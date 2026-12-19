# R Graphics Invariants for Data Factory OS (R Markdown & Quarto)
# Reads shared tokens from worker/contracts/design_tokens.json when available
# so Python and R deliverables share identical colors, gridlines, and typography.

suppressPackageStartupMessages({
  library(ggplot2)
})

read_factory_tokens <- function(tokens_path = NULL) {
  defaults <- list(
    colors = list(
      navy_primary = "#00205B",
      navy_secondary = "#1E3A8A",
      cobalt_mid = "#2563EB",
      amber_accent = "#D97706",
      crimson_alert = "#BE123C",
      slate_muted = "#64748B",
      slate_light = "#94A3B8",
      grid_subtle = "#E2E8F0",
      grid_faint = "#F1F5F9",
      text_ink = "#0F172A",
      text_body = "#1E293B",
      text_secondary = "#334155"
    ),
    layout = list(
      dpi_raster = 300
    )
  )

  candidates <- c(
    tokens_path,
    file.path("worker", "contracts", "design_tokens.json"),
    file.path("..", "worker", "contracts", "design_tokens.json"),
    file.path("..", "..", "worker", "contracts", "design_tokens.json")
  )
  candidates <- Filter(function(p) !is.null(p) && nzchar(p) && file.exists(p), candidates)

  if (length(candidates) > 0 && requireNamespace("jsonlite", quietly = TRUE)) {
    parsed <- tryCatch(jsonlite::fromJSON(candidates[[1]], simplifyVector = TRUE), error = function(e) NULL)
    if (is.list(parsed) && !is.null(parsed$colors)) {
      return(parsed)
    }
  }
  return(defaults)
}

FACTORY_TOKENS <- read_factory_tokens()

# Unified semantic palette aligned with design_tokens.json
COL_EXECUTIVE_NAVY      <- FACTORY_TOKENS$colors$navy_primary
COL_EXECUTIVE_BLUE      <- FACTORY_TOKENS$colors$navy_secondary
COL_EXECUTIVE_COBALT    <- FACTORY_TOKENS$colors$cobalt_mid
COL_EXECUTIVE_SLATE     <- FACTORY_TOKENS$colors$slate_muted
COL_EXECUTIVE_SLATE_LT  <- FACTORY_TOKENS$colors$slate_light
COL_EXECUTIVE_CRIMSON   <- FACTORY_TOKENS$colors$crimson_alert
COL_EXECUTIVE_AMBER     <- FACTORY_TOKENS$colors$amber_accent
# Keep legacy alias mapped to warm amber so existing R scripts stay consistent without breaking calls
COL_EXECUTIVE_ORANGE    <- FACTORY_TOKENS$colors$amber_accent
COL_EXECUTIVE_DARK      <- FACTORY_TOKENS$colors$text_ink
COL_EXECUTIVE_GRID      <- FACTORY_TOKENS$colors$grid_subtle
COL_EXECUTIVE_GRID_FAINT <- FACTORY_TOKENS$colors$grid_faint

theme_executive_factory <- function(base_size = 10.5, show_axis_titles = TRUE, base_family = "") {
  t <- theme_minimal(base_size = base_size, base_family = base_family) +
    theme(
      plot.title.position = "plot",
      plot.caption.position = "plot",
      plot.title = element_text(face = "bold", size = base_size * 1.12, color = COL_EXECUTIVE_NAVY, hjust = 0),
      plot.subtitle = element_text(size = base_size * 0.88, color = "#475569", hjust = 0, margin = margin(b = 8)),
      plot.caption = element_text(size = base_size * 0.74, color = COL_EXECUTIVE_SLATE, hjust = 0, face = "italic", margin = margin(t = 6)),
      plot.margin = margin(t = 10, r = 18, b = 10, l = 12),
      panel.grid.minor = element_blank(),
      panel.grid.major.x = element_blank(),
      panel.grid.major.y = element_line(color = COL_EXECUTIVE_GRID, linewidth = 0.45, linetype = "dashed"),
      axis.line.x = element_line(color = "#CBD5E1", linewidth = 0.55),
      axis.line.y = element_blank(),
      axis.ticks = element_blank(),
      axis.text = element_text(size = base_size * 0.82, color = FACTORY_TOKENS$colors$text_secondary),
      legend.position = "top",
      legend.title = element_blank()
    )
  if (show_axis_titles) {
    t <- t + theme(
      axis.title.x = element_text(size = base_size * 0.85, color = COL_EXECUTIVE_DARK, face = "bold", margin = margin(t = 6)),
      axis.title.y = element_text(angle = 90, size = base_size * 0.85, color = COL_EXECUTIVE_DARK, face = "bold", margin = margin(r = 6))
    )
  }
  return(t)
}

# Format integer counts with uniform thousands separators (default EN comma for backward compatibility)
format_counts_comma <- function(x) {
  format(x, big.mark = ",", trim = TRUE, scientific = FALSE)
}

# Locale-aware formatting aligned with Python i18n and DeliverableSpec.lang
format_counts_locale <- function(x, lang = "en") {
  is_it <- tolower(trimws(lang)) == "it"
  big_m <- if (is_it) "." else ","
  dec_m <- if (is_it) "," else "."
  format(round(x), big.mark = big_m, decimal.mark = dec_m, trim = TRUE, scientific = FALSE)
}

format_metric_locale <- function(x, decimals = 1, unit = "", lang = "en") {
  is_it <- tolower(trimws(lang)) == "it"
  big_m <- if (is_it) "." else ","
  dec_m <- if (is_it) "," else "."
  num_str <- formatC(x, format = "f", digits = decimals, big.mark = big_m, decimal.mark = dec_m)
  if (!nzchar(unit)) {
    return(num_str)
  }
  if (unit %in% c("€", "$")) {
    return(paste0(unit, " ", num_str))
  }
  if (startsWith(unit, "%")) {
    return(paste0(num_str, unit))
  }
  return(paste(num_str, unit))
}

# Save dual publication outputs (vector PDF + 300 DPI PNG) matching Data Factory chart dimensions
save_dual_figure <- function(plot_obj, stem, out_dir = "output/figures", width = 8.2, height = 4.2, dpi = NULL) {
  if (!dir.exists(out_dir)) {
    dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  }
  target_dpi <- if (is.null(dpi)) as.numeric(FACTORY_TOKENS$layout$dpi_raster) else dpi
  pdf_path <- file.path(out_dir, paste0(stem, ".pdf"))
  png_path <- file.path(out_dir, paste0(stem, ".png"))
  ggsave(pdf_path, plot = plot_obj, width = width, height = height, units = "in", bg = "white")
  ggsave(png_path, plot = plot_obj, width = width, height = height, units = "in", dpi = target_dpi, bg = "white")
  invisible(list(pdf = pdf_path, png = png_path))
}

# Factorize categories matching the exact row sequence of a summary table (top-to-bottom in plot)
order_categories_by_table <- function(categories) {
  factor(categories, levels = rev(unique(categories)))
}
