#!/usr/bin/env Rscript
# Generate src/rust/vendor.tar.xz and inst/AUTHORS for CRAN offline builds.

rust_dir <- normalizePath("src/rust", mustWork = TRUE)
vendor_dir <- file.path(rust_dir, "vendor")
archive_path <- file.path(rust_dir, "vendor.tar.xz")

unlink(c(vendor_dir, archive_path), recursive = TRUE)

vendor_cfg <- system2(
  "cargo",
  c("vendor", vendor_dir, "--manifest-path", file.path(rust_dir, "Cargo.toml")),
  stdout = TRUE
)
status <- attr(vendor_cfg, "status")
if (!is.null(status) && status != 0L) {
  stop("cargo vendor failed with exit code ", status, call. = FALSE)
}
cfg_lines <- vendor_cfg[!grepl("^To use vendored sources|^\\s*$", vendor_cfg)]
cfg_lines <- sub('^directory\\s*=\\s*".*"$', 'directory = "rust/vendor"', cfg_lines)
if (length(cfg_lines)) {
  writeLines(cfg_lines, "src/cargo_vendor_config.toml", useBytes = TRUE)
}

# Optionally vendor local sibling core crates when requested
if (identical(Sys.getenv("XMAXENT_VENDOR_SIBLINGS"), "1")) {
  copy_sibling_crate <- function(rel_dir, crate_name, ws_rel = NULL) {
    local_dir <- normalizePath(rel_dir, mustWork = FALSE)
    if (!dir.exists(local_dir)) return(invisible(FALSE))
    dst <- file.path(vendor_dir, crate_name)
    unlink(dst, recursive = TRUE)
    dir.create(dst, recursive = TRUE, showWarnings = FALSE)
    toml_lines <- readLines(file.path(local_dir, "Cargo.toml"), warn = FALSE, encoding = "UTF-8")
    if (!is.null(ws_rel)) {
      ws_path <- normalizePath(ws_rel, mustWork = FALSE)
      if (file.exists(ws_path)) {
        ws_lines <- readLines(ws_path, warn = FALSE, encoding = "UTF-8")
        for (k in c("version", "edition", "license", "rust-version", "authors")) {
          pat <- paste0("^\\s*", k, "\\.workspace\\s*=\\s*true\\s*$")
          if (any(grepl(pat, toml_lines))) {
            hit <- grep(paste0("^\\s*", k, "\\s*="), ws_lines, value = TRUE)
            if (length(hit)) {
              toml_lines <- sub(pat, hit[1L], toml_lines)
            }
          }
        }
      }
    }
    writeLines(toml_lines, file.path(dst, "Cargo.toml"), useBytes = TRUE)
    file.copy(file.path(local_dir, "src"), dst, recursive = TRUE)
    writeLines('{"files":{},"package":null}', file.path(dst, ".cargo-checksum.json"), useBytes = TRUE)
    invisible(TRUE)
  }

  copy_sibling_crate("../maxentrust/src/rust/core", "maxentrust")
  copy_sibling_crate("../lkj/src/rust/core", "lkj-core")
  copy_sibling_crate("../xaoa/src/rust/core", "xaoa-core")
  copy_sibling_crate("../xsolver/crates/xsolver-core", "xsolver-core", "../xsolver/Cargo.toml")
  copy_sibling_crate("../xgrad/crates/xgrad-core", "xgrad-core", "../xgrad/Cargo.toml")
  copy_sibling_crate("../xmanifold/crates/xmanifold-core", "xmanifold-core", "../xmanifold/Cargo.toml")
}

crates <- sort(list.dirs(vendor_dir, full.names = TRUE, recursive = FALSE))
entries <- character(0)

extract_package_section <- function(lines) {
  pkg_start <- grep("^\\[package\\]\\s*$", lines)
  if (!length(pkg_start)) return(lines)
  start_idx <- pkg_start[1L] + 1L
  if (start_idx > length(lines)) return(character(0))
  rest <- lines[start_idx:length(lines)]
  next_sec <- grep("^\\[", rest)
  if (length(next_sec)) {
    if (next_sec[1L] == 1L) return(character(0))
    rest <- rest[1L:(next_sec[1L] - 1L)]
  }
  rest
}

extract_field <- function(lines, key) {
  hit <- grep(paste0("^\\s*", key, "\\s*="), lines, value = TRUE)
  if (!length(hit)) return("")
  val <- sub(paste0("^\\s*", key, "\\s*=\\s*"), "", hit[1L])
  val <- sub("\\s*#.*$", "", val)
  gsub('^[\'"]|[\'"]$', "", trimws(val))
}

for (crate_path in crates) {
  toml_path <- file.path(crate_path, "Cargo.toml")
  if (!file.exists(toml_path)) next
  lines <- readLines(toml_path, warn = FALSE, encoding = "UTF-8")
  pkg_lines <- extract_package_section(lines)

  nm <- extract_field(pkg_lines, "name")
  if (!nzchar(nm)) nm <- basename(crate_path)
  ver <- extract_field(pkg_lines, "version")
  lic <- extract_field(pkg_lines, "license")
  if (!nzchar(lic)) lic <- "MIT"
  entries <- c(entries, sprintf("- %s %s (%s)", nm, ver, lic))

  unlink(file.path(crate_path, c(".github", ".circleci")), recursive = TRUE)
  if (!any(grepl("^\\s*\\[\\[(test|bench|example)\\]\\]", lines))) {
    unlink(file.path(crate_path, c("tests", "benches", "examples")), recursive = TRUE)
  }
  checksum_path <- file.path(crate_path, ".cargo-checksum.json")
  if (file.exists(checksum_path)) {
    cs_txt <- paste(readLines(checksum_path, warn = FALSE, encoding = "UTF-8"), collapse = "")
    pkg_m <- regmatches(cs_txt, regexpr('"package"\\s*:\\s*"[0-9a-fA-F]+"', cs_txt))
    new_cs <- if (length(pkg_m) && nzchar(pkg_m[1L])) {
      paste0('{"files":{},', pkg_m[1L], "}")
    } else {
      '{"files":{},"package":null}'
    }
    writeLines(new_cs, checksum_path, useBytes = TRUE)
  }
}

dir.create("inst", showWarnings = FALSE)
writeLines(
  c("Authors of vendored Rust crates included in xmaxent:", "", entries),
  "inst/AUTHORS",
  useBytes = TRUE
)

old_wd <- setwd(rust_dir)
on.exit(setwd(old_wd), add = TRUE)
tar_res <- utils::tar("vendor.tar.xz", files = "vendor", compression = "xz", tar = "internal")
if (tar_res != 0L) stop("Failed to create vendor.tar.xz", call. = FALSE)
unlink("vendor", recursive = TRUE)
cat(sprintf("Created %s (%.2f MB) and inst/AUTHORS (%d crates).\n",
            archive_path, file.info(archive_path)$size / (1024^2), length(entries)))
