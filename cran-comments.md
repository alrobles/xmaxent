## Test environments

- local Ubuntu 24.04.5 LTS, R 4.3.3, rustc 1.100.1
- GitHub Actions: ubuntu-latest (R release), macos-latest (R release), windows-latest (R release)

## R CMD check results

0 errors | 0 package warnings | 4 notes

* New submission.
* Enhances not in mainstream repositories (optional sibling ecosystem packages
  being released in coordinated waves).
* Installed package size / Rust vendored crates (`tools/vendor.R` creates
  offline `src/rust/vendor.tar.xz` and `inst/AUTHORS` for 18 crates).
* Compiler flags (`-mno-omit-leaf-frame-pointer` from system R Makeconf).
