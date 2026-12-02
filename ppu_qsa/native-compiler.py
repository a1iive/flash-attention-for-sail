#!/usr/bin/env python3
"""Adapt the upstream build flags to the native PPU SDK 2.2 compiler."""

import os
from pathlib import Path
import sys

sdk = Path(os.environ['PPU_SDK']).resolve()
cuda = Path(os.environ['CUDA_HOME']).resolve()
recipe = Path(__file__).resolve().parent
args = iter(sys.argv[1:])
command = [str(sdk / 'bin/hgcc'), '-I' + str(recipe), '-I' + str(sdk / 'include')]

for value in args:
    if value == '--compiler-options':
        command.extend(('-Xcompiler', next(args).strip("'\"")))
    elif value == '-Xfatbin':
        option = next(args)
        if option != '--compress-all':
            raise ValueError(f'Unsupported fatbinary option {option}')
        command.append('--compress-mode=size')
    elif value not in ('--expt-relaxed-constexpr', '-I' + str(cuda / 'include')) and not value.startswith(('-gencode=', '--generate-code=')):
        command.append(value)

if not {'-arch=ppu_10', '-arch=ppu_15'}.issubset(command):
    raise ValueError('The wheel must include both PPU architecture targets')
os.execv(command[0], command)
