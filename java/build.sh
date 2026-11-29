#!/usr/bin/env bash
# build.sh — Compile all Java sources and package them as inst/java/maxent_mini.jar
#
# Run from the repository root:
#   cd java && ./build.sh
# or from the java/ directory:
#   ./build.sh
#
# Output: ../inst/java/maxent_mini.jar
#
# Requirements: JDK 11 or later (tested with OpenJDK 17).

set -euo pipefail

# Resolve the directory containing this script so the build works regardless
# of the working directory from which it is invoked.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "${SCRIPT_DIR}")"

SRC_DIR="${SCRIPT_DIR}"
OUT_DIR="${SCRIPT_DIR}/classes"
JAR_PATH="${REPO_ROOT}/inst/java/maxent_mini.jar"

echo "==> Compiling Java sources in ${SRC_DIR} ..."
mkdir -p "${OUT_DIR}"
javac -d "${OUT_DIR}" \
    "${SRC_DIR}/Feature.java" \
    "${SRC_DIR}/LinearFeature.java" \
    "${SRC_DIR}/QuadraticFeature.java" \
    "${SRC_DIR}/ProductFeature.java" \
    "${SRC_DIR}/FeaturedSpace.java" \
    "${SRC_DIR}/Sequential.java" \
    "${SRC_DIR}/MaxentJavaRunner.java"

echo "==> Packaging ${JAR_PATH} ..."
mkdir -p "$(dirname "${JAR_PATH}")"
jar cf "${JAR_PATH}" -C "${OUT_DIR}" .

echo "==> Cleaning up class files ..."
rm -rf "${OUT_DIR}"

echo "==> Done.  JAR written to ${JAR_PATH}"
