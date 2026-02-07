# TokenSmiths

Language model demo trained on the **isp.txt** Shakespeare corpus. Generation uses n-gram (bigram/trigram) sampling with temperature and top-p.

## Build the model (from isp.txt)

```bash
node build-model.js
```

This reads `isp.txt` and writes `isp-model.json` (~2.7MB). Run this once before deploying.

## Run locally

```bash
npx serve .
```

Then open the URL (e.g. http://localhost:3000). **Do not** open `index.html` directly (file://); the app must load `isp-model.json` over HTTP.

## Deploy to Netlify

1. Run `node build-model.js` so `isp-model.json` exists.
2. Deploy the **folder** that contains:
   - `index.html`
   - `isp-model.json`
3. Drag that folder into Netlify (Deploy manually) or connect the repo and set publish directory to this folder.

## Dataset

- **isp.txt** – Full corpus (~40k lines, ~204k tokens). Used to build the n-gram model.
- **isp-model.json** – Precomputed vocab, bigrams, and trigrams. Loaded by the app at runtime.
