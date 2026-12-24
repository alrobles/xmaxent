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

# Optionally vendor local sibling `maxentrust` and `lkj-core` crates when requested
if (identical(Sys.getenv("XMAXENT_VENDOR_SIBLINGS"), "1")) {
  local_core <- normalizePath("../maxentrust/src/rust/core", mustWork = FALSE)
  if (dir.exists(local_core)) {
    dst_core <- file.path(vendor_dir, "maxentrust")
    unlink(dst_core, recursive = TRUE)
    dir.create(dst_core, recursive = TRUE, showWarnings = FALSE)
    file.copy(file.path(local_core, "Cargo.toml"), file.path(dst_core, "Cargo.toml"), overwrite = TRUE)
    file.copy(file.path(local_core, "src"), dst_core, recursive = TRUE)
    writeLines('{"files":{},"package":null}', file.path(dst_core, ".cargo-checksum.json"), useBytes = TRUE)
  }

  local_lkj <- normalizePath("../lkj/src/rust/core", mustWork = FALSE)
  if (dir.exists(local_lkj)) {
    dst_lkj <- file.path(vendor_dir, "lkj-core")
    unlink(dst_lkj, recursive = TRUE)
    dir.create(dst_lkj, recursive = TRUE, showWarnings = FALSE)
    file.copy(file.path(local_lkj, "Cargo.toml"), file.path(dst_lkj, "Cargo.toml"), overwrite = TRUE)
    file.copy(file.path(local_lkj, "src"), dst_lkj, recursive = TRUE)
    writeLines('{"files":{},"package":null}', file.path(dst_lkj, ".cargo-checksum.json"), useBytes = TRUE)
  }

  local_xaoa <- normalizePath("../xaoa/src/rust/core", mustWork = FALSE)
  if (dir.exists(local_xaoa)) {
    dst_xaoa <- file.path(vendor_dir, "xaoa-core")
    unlink(dst_xaoa, recursive = TRUE)
    dir.create(dst_xaoa, recursive = TRUE, showWarnings = FALSE)
    file.copy(file.path(local_xaoa, "Cargo.toml"), file.path(dst_xaoa, "Cargo.toml"), overwrite = TRUE)
    file.copy(file.path(local_xaoa, "src"), dst_xaoa, recursive = TRUE)
    writeLines('{"files":{},"package":null}', file.path(dst_xaoa, ".cargo-checksum.json"), useBytes = TRUE)
  }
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
tar_res <- system2("tar", c("-cJf", "vendor.tar.xz", "vendor"))
if (tar_res != 0L) stop("Failed to create vendor.tar.xz", call. = FALSE)
unlink("vendor", recursive = TRUE)
cat(sprintf("Created %s (%.2f MB) and inst/AUTHORS (%d crates).\n",
            archive_path, file.info(archive_path)$size / (1024^2), length(entries)))
