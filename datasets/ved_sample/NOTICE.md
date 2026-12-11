# VED sample: source and licence

These files are a subset of the **Vehicle Energy Dataset (VED)** by Geunseob Oh, David J. LeBlanc and Huei Peng,
University of Michigan: https://github.com/gsoh/VED. Licensed under the Apache License 2.0
(https://www.apache.org/licenses/LICENSE-2.0); a copy of the licence as published with VED is in `LICENSE-VED`.

Paper: G. Oh, D. J. LeBlanc, H. Peng, "Vehicle Energy Dataset (VED), A Large-scale Dataset for Vehicle Energy
Consumption Research", IEEE Transactions on Intelligent Transportation Systems, 2020.
https://doi.org/10.1109/TITS.2020.3035596

## Changes made

- `ved_171101_week.csv.gz`, `ved_171108_week.csv.gz`, `ved_180718_week.csv.gz`: the weekly dynamic-data files
  for 2017-11-01, 2017-11-08 and 2018-07-18, cut to the first 30 vehicles present in all three weeks and to the
  columns DayNum, VehId, Trip, Timestamp(ms), Vehicle Speed, MAF, Engine RPM, Absolute Load and OAT. Values are
  unchanged. Built with `tools/build_ved_sample.py`.
- `vehicles.csv`: VehId and powertrain for those 30 vehicles, taken from the VED static data sheets
  (`Vehicle Type` for ICE/HEV, `EngineType` for PHEV/EV).

Faults used in the demo (`tools/faults.py`) are injected at run time and never written into these files.
