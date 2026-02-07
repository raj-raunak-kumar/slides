
const fs = require('fs');
try {
    const data = JSON.parse(fs.readFileSync('marcus-model.json', 'utf8'));
    const layer0 = data.transformerWeights.layers[0];
    console.log("Layer 0 keys:", Object.keys(layer0));
    console.log("Has ln1_gamma:", !!layer0.ln1_gamma);
    console.log("Has lnFinal_gamma:", !!data.transformerWeights.lnFinal_gamma);
} catch (e) {
    console.error("Error:", e.message);
}
