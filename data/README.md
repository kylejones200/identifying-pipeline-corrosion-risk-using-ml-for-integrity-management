# Data

The analysis reads `incident_gas_transmission_gathering_jan2010_present.txt` from this folder,
from the folder in `MEDIUM_DATA_DIR`, or from the path given with `--phmsa`.

1. Open [PHMSA incident data](https://www.phmsa.dot.gov/data-and-statistics/pipeline/distribution-transmission-gathering-lng-and-liquid-accident-and-incident-data)
   in a browser. The site answers command-line downloads with HTTP 403.
2. Download **Gas Transmission & Gathering Incident Data - January 2010 to present (ZIP)**.
3. Unzip the `.txt` here.

SHA-256 of the `.txt` behind `output.log`:
`3dccc17a9c750afc7031e5333437eff325426c35d2d2fe90d3ba9b7f5fc2dc05`. PHMSA replaces the file as
reports arrive, so a later download gives a different hash and slightly different numbers; the log
states which one was read.

The export holds names, emails and phone numbers of reporting staff. It is git-ignored and those
columns are never read.
