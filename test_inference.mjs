
import { TokenSmithsEngine, tokenize } from './inference.js';

// Mock Fetch for Ollama
global.fetch = async (url) => {
    console.log(`[MockFetch] Calling ${url}`);
    return {
        ok: true,
        json: async () => ({ response: "Refined output from Ollama" })
    };
};

const runTest = async () => {
    console.log("--- Starting Inference Test ---");
    const engine = new TokenSmithsEngine();

    // Load Real Model Data
    const fs = await import('fs');
    const modelData = JSON.parse(fs.readFileSync('marcus-model.json', 'utf8'));

    // Normalize weights to match inference structure if slightly different?
    // build-model.js exports directly compatible structure now.

    // engine.setModelData(modelData);
    // console.log("Model data set.");

    engine.setModelData(modelData);
    console.log("Model data set.");

    const params = {
        predictionLength: 5,
        temperature: 0.7,
        topP: 0.9,
        nGramOrder: 2,
        mixingWeight: 0.5 // Test hybrid mixing
    };

    const userInput = "the soul";
    console.log(`Input: "${userInput}"`);

    // Test 1: Basic Generation (N-gram/Transformer mix)
    const result = await engine.generate(userInput, params, null, (msg) => console.log("[Log]", msg));
    console.log("Generated:", result.generated);

    // Test 2: Ollama Integrated
    const ollamaConfig = {
        enabled: true,
        url: "http://localhost:11434",
        model: "llama3.2",
        personaName: "Marcus"
    };

    const result2 = await engine.generate(userInput, params, ollamaConfig, (msg) => console.log("[Log]", msg));
    console.log("Generated with Ollama:", result2.generated);

    console.log("--- Test Complete ---");
};

runTest().catch(console.error);
