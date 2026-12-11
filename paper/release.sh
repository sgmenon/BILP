#!/usr/bin/env bash
suffix=${1:-}
ARTIFACT="release${suffix}.zip"
cd "$(dirname "$(realpath "$0")")" && rm -f ${ARTIFACT} && zip ${ARTIFACT} \
  main.tex main.bbl sn-jnl.cls sn-basic.bst \
  figures/neuron.png \
  figures/*.pdf \
  figures/*.png