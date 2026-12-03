# Phase 7 — interactive Brain Studio

Research-only local React/TypeScript and Three.js viewer. Default geometry and slices are a procedural phantom, explicitly not human anatomy. No atlas, MRI, participant data or trained model is bundled. No server, upload or analytics code; external link opens the reference only when clicked. Region selection changes anatomy visualization, never the prediction.

## Start
Node.js 22 recommended:
```sh
cd studio
npm install
npm test
npm run build
npm run dev
```
Open the printed localhost address. Direct dependencies are pinned; transitive npm lockfile and browser-based smoke testing are still pending. WebGL is required for 3D only; slices remain usable on rendering failure.

## Import authorized atlas
CerebrA reference: https://doi.org/10.1038/s41597-020-0557-9 and https://nist.mni.mcgill.ca/cerebra/. Obtain an authorized MRI template, corresponding discrete label NIfTI and official matching region table; verify release, license and correspondence independently. This is a general aligned-volume adapter, not a validated release-specific CerebrA parser. No automatic registration. CSV requires id,name and optional #RRGGBB color; background 0 is omitted. Ensure names match official labels.

```sh
python -m pip install -r requirements-atlas.txt
python -m unittest discover -s tests_atlas -v
python -m neurofusion.atlas --mri data/local/template.nii.gz --atlas data/local/labels.nii.gz --regions data/local/regions.csv --source "Verified local release and citation" --output artifacts/atlas.json
```
Import the JSON in Studio. Converter reorients to canonical RAS+ and rejects oblique/mismatched affine grids, noninteger/unknown labels and unsupported dimensions. Unknown spatial units require explicit acknowledgement. Deterministic stride sampling limits each dimension to 96; may omit small regions (recorded in provenance). MRI windowed to 8-bit display intensity, labels retained as uint16; no quantitative MRI analysis. X-fastest voxel order; source affine and hashes recorded. Surface uses exposed voxel faces rather than smooth anatomical meshes; capped at 250,000 faces. 3D uses centered aspect-preserving relative coordinates; slice coordinates correspond to sampled voxel centers. Not a clinical or registration tool. Import validation checks structure, not scientific authenticity.

## Prediction evidence
Import local Phase 5 predictions.csv from an authorized run. The parser accepts the exact scalar CSV schema, strips identifiers from in-memory displayed objects and rejects inconsistent availability/weights/abstention. User-imported evidence is not authenticated. No raw brain activity, no individual emotion localization, no claim of live inference. Raw expert deviations are not attribution of nonlinear calibrated output. For no accepted inference, display abstention rather than a high-rating probability. Demo values are illustrative.

## Verification
Seven frontend contract tests and six NIfTI adapter fixture tests. No real CerebrA validation or browser interaction tests yet. Gesture/eye tracking, streaming inference and live device support are Phase 8 work. No human-participant recruitment without ethical approval. Keep local data outside Git.
