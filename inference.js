
// --- Math & Utility Helpers ---
const matMulAndAddBias = (vec, mat, bias) => {
    if (!vec || !mat) return null;
    const d = vec.length;
    const outDim = mat[0] ? mat[0].length : 0;
    const res = new Array(outDim).fill(0);
    for (let j = 0; j < outDim; j++) {
        let sum = 0;
        for (let i = 0; i < d; i++) {
            sum += vec[i] * (mat[i] ? mat[i][j] : 0);
        }
        res[j] = sum + (bias ? bias[j] : 0);
    }
    return res;
};

const matMul = (vec, mat) => matMulAndAddBias(vec, mat, null);
const vecAdd = (v1, v2) => v1.map((x, i) => x + v2[i]);
const softmax = (vec) => {
    const max = Math.max(...vec);
    const exps = vec.map(x => Math.exp(x - max));
    const sum = exps.reduce((a, b) => a + b, 0);
    return exps.map(x => x / sum);
};
const relu = (vec) => vec.map(x => Math.max(0, x));

export const tokenize = (text) => {
    return String(text)
        .replace(/[^\w\s']/g, ' ')
        .replace(/\s+/g, ' ')
        .trim()
        .toLowerCase()
        .split(/\s+/)
        .filter(Boolean);
};

export const sanitizeQuotes = (text) => {
    if (!text || typeof text !== 'string') return text;
    return text
        .replace(/^["\s]+|["\s]+$/g, '')
        .replace(/\s*"\s*/g, ' ')
        .replace(/\s{2,}/g, ' ')
        .trim();
};

export const FALLBACK_VOCAB = ['the', 'soul', 'nature', 'reason', 'man', 'things', 'mind', 'life', 'good', 'evil', 'death', 'god', 'virtue', 'justice', 'truth', 'body', 'spirit', 'present', 'that', 'and', 'to', 'of', 'is', 'in', 'for', 'not', 'with', 'be', 'as', 'so'];

export class TokenSmithsEngine {
    constructor() {
        this.modelData = null;
    }

    setModelData(data) {
        this.modelData = data;
    }

    getVocab() {
        return this.modelData ? this.modelData.vocab : FALLBACK_VOCAB;
    }

    // --- LayerNorm Math ---
    layerNorm(vec, gamma, beta) {
        const mean = vec.reduce((a, b) => a + b, 0) / vec.length;
        const variance = vec.reduce((a, b) => a + Math.pow(b - mean, 2), 0) / vec.length;
        const std = Math.sqrt(variance + 1e-6);
        const norm = vec.map(x => (x - mean) / std);
        // If gamma/beta not provided (legacy model), return standard norm
        if (!gamma || !beta) return norm;
        return norm.map((x, i) => x * gamma[i] + beta[i]);
    }

    // --- Core Transformer Logic ---
    runTransformer(tokens) {
        try {
            const modelData = this.modelData;
            if (!modelData || !modelData.embeddings || !modelData.transformerWeights) return { output: tokens, attention: [] };

            const { embeddings, transformerWeights: W } = modelData;
            const config = modelData.config || { dModel: 36, heads: 6, layers: 1 }; // Fallback
            const d_model = config.dModel;
            const n_heads = config.heads;
            const d_head = d_model / n_heads;

            // 1. Embeddings + Learned Positional Encoding
            let X = tokens.map((t, i) => {
                const emb = embeddings[t] || Array(d_model).fill(0);
                let pos = (W.W_pos && W.W_pos[i] && W.W_pos[i].length === d_model) ? W.W_pos[i] : Array(d_model).fill(0);
                return vecAdd(emb, pos);
            });

            const attentionMatrix = [];

            // 2. Layers (Pre-LN)
            const layers = W.layers || [W]; // Support legacy single-layer obj if exists

            for (let lIdx = 0; lIdx < layers.length; lIdx++) {
                const layer = layers[lIdx];

                // --- Block 1: Attention ---
                // Pre-LN
                const X_norm1 = X.map(x => this.layerNorm(x, layer.ln1_gamma, layer.ln1_beta));

                const heads = layer.heads || [{ Wq: W.Wq, Wk: W.Wk, Wv: W.Wv }]; // Fallback
                const headOutputs = [];

                for (let h = 0; h < heads.length; h++) {
                    const H = heads[h];
                    const safeMatMul = (x, W) => {
                        const res = matMul(x, W);
                        if (!res) {
                            // Fallback for dimension mismatch safety
                            const dim = (H.Wq && H.Wq[0]) ? H.Wq[0].length : d_head;
                            return new Array(dim).fill(0);
                        }
                        return res;
                    };

                    const Q = X_norm1.map(x => safeMatMul(x, H.Wq));
                    const K = X_norm1.map(x => safeMatMul(x, H.Wk));
                    const V = X_norm1.map(x => safeMatMul(x, H.Wv));

                    const headZ = [];
                    const seqLen = X.length;
                    const captureAttn = (lIdx === layers.length - 1 && h === 0);

                    for (let i = 0; i < seqLen; i++) {
                        // Scores
                        const q = Q[i];
                        const scores = K.map(k => {
                            let dot = 0;
                            if (q && k) {
                                for (let d = 0; d < d_head; d++) dot += (q[d] || 0) * (k[d] || 0);
                            }
                            return dot / Math.sqrt(d_head);
                        });

                        // Mask
                        for (let j = 0; j < seqLen; j++) if (j > i) scores[j] = -1e9;

                        const weights = softmax(scores);
                        if (captureAttn) attentionMatrix.push(weights);

                        // Context
                        const ctx = new Array(d_head).fill(0);
                        for (let j = 0; j < seqLen; j++) {
                            const w = weights[j];
                            const v = V[j];
                            for (let d = 0; d < d_head; d++) ctx[d] += w * (v[d] || 0);
                        }
                        headZ.push(ctx);
                    }
                    headOutputs.push(headZ);
                }

                // Concat & Project (Wo)
                const Concat = X.map((_, i) => {
                    const row = [];
                    for (let h = 0; h < heads.length; h++) {
                        row.push(...headOutputs[h][i]);
                    }
                    return row;
                });

                const AttnOut = Concat.map(c => matMul(c, layer.Wo || W.Wo));

                // Residual 1
                const X_resid1 = X.map((x, i) => vecAdd(x, AttnOut[i]));

                // --- Block 2: FFN ---
                // Pre-LN
                const X_norm2 = X_resid1.map(x => this.layerNorm(x, layer.ln2_gamma, layer.ln2_beta));

                const X_ffn = X_norm2.map(x => {
                    let h1 = matMulAndAddBias(x, layer.W1 || W.W1, layer.b1 || W.b1);
                    h1 = relu(h1);
                    let out = matMulAndAddBias(h1, layer.W2 || W.W2, layer.b2 || W.b2);
                    return out;
                });

                // Residual 2
                X = X_resid1.map((x, i) => vecAdd(x, X_ffn[i]));
            }

            // 3. Final Norm (Pre-LN standard has final norm before unembed)
            X = X.map(x => this.layerNorm(x, W.lnFinal_gamma, W.lnFinal_beta));

            return { output: tokens, attention: attentionMatrix, lastHiddenState: X[X.length - 1] };
        } catch (e) {
            console.error("Transformer layer failed:", e);
            return { output: tokens, attention: [] };
        }
    }

    getTransformerProbs(tokens) {
        if (!this.modelData || !this.modelData.embeddings) return null;
        const { lastHiddenState } = this.runTransformer(tokens);
        if (!lastHiddenState) return null;

        const vocab = this.modelData.vocab;
        const logits = vocab.map(w => {
            const emb = this.modelData.embeddings[w];
            if (!emb) return -1e9;
            let dot = 0;
            for (let i = 0; i < emb.length; i++) dot += lastHiddenState[i] * emb[i];
            return dot;
        });

        return softmax(logits);
    }

    getNgramProbs(tokens, nGramOrder) {
        if (!this.modelData) return null;
        const vocab = this.modelData.vocab;
        const vocabIdx = new Map(vocab.map((w, i) => [w, i]));
        const out = tokens;

        let counts = null;

        // 4-gram
        if (!counts && nGramOrder >= 4 && this.modelData.fourgrams) {
            const last3 = out.slice(-3);
            if (last3.length === 3) {
                const key = last3.map(w => vocabIdx.get(w)).join(' ');
                if (this.modelData.fourgrams[key]) counts = this.modelData.fourgrams[key];
            }
        }

        // 3-gram
        if (!counts && nGramOrder >= 3 && this.modelData.trigrams) {
            const last2 = out.slice(-2);
            if (last2.length === 2) {
                const key = last2.map(w => vocabIdx.get(w)).join(' ');
                if (this.modelData.trigrams[key]) counts = this.modelData.trigrams[key];
            }
        }

        // 2-gram
        if (!counts && this.modelData.bigrams) {
            const last1 = out.slice(-1);
            if (last1.length === 1) {
                const key = String(vocabIdx.get(last1[0]));
                if (this.modelData.bigrams[key]) counts = this.modelData.bigrams[key];
            }
        }

        // 1-gram
        if (!counts) counts = this.modelData.unigrams;

        if (!counts) return null;

        const probs = new Array(vocab.length).fill(0);
        let total = 0;
        const indices = Object.keys(counts);
        for (const idx of indices) total += counts[idx];

        for (const idx of indices) {
            probs[parseInt(idx)] = counts[idx] / total;
        }
        return probs;
    }

    sampleFromProbs(probs, vocab, temperature = 1.0, topP = 1.0) {
        let logProbs = probs.map(p => Math.log(p + 1e-10) / temperature);
        const maxLog = Math.max(...logProbs);
        let expProbs = logProbs.map(lp => Math.exp(lp - maxLog));
        let sumExp = expProbs.reduce((a, b) => a + b, 0);
        let adjustedProbs = expProbs.map(p => p / sumExp);

        if (topP < 1.0) {
            const sortedIndices = adjustedProbs.map((p, i) => ({ p, i })).sort((a, b) => b.p - a.p);
            let cumSum = 0;
            let cutoffIndex = sortedIndices.length - 1;
            for (let k = 0; k < sortedIndices.length; k++) {
                cumSum += sortedIndices[k].p;
                if (cumSum >= topP) {
                    cutoffIndex = k;
                    break;
                }
            }
            const validIndices = new Set(sortedIndices.slice(0, cutoffIndex + 1).map(x => x.i));
            adjustedProbs = adjustedProbs.map((p, i) => validIndices.has(i) ? p : 0);
            const newSum = adjustedProbs.reduce((a, b) => a + b, 0);
            adjustedProbs = adjustedProbs.map(p => p / newSum);
        }

        let r = Math.random();
        let cum = 0;
        for (let i = 0; i < adjustedProbs.length; i++) {
            cum += adjustedProbs[i];
            if (r < cum) return vocab[i];
        }
        return vocab[adjustedProbs.length - 1];
    }

    async generate(userInput, params, ollamaConfig = null, logCallback = () => { }) {
        const generatedTokens = [];
        const currentTokens = tokenize(userInput);
        const vocab = this.getVocab();

        // Sequential Generation Loop
        for (let step = 0; step < params.predictionLength; step++) {
            const temp = Math.max(0.01, params.temperature);
            const topP = Math.max(0.01, Math.min(1, params.topP));
            const lambda = (params.mixingWeight !== undefined) ? params.mixingWeight : 0.5;

            // 1. Get N-Gram Probs
            let ngramProbs = null;
            if (params.nGramOrder >= 2) {
                try {
                    ngramProbs = this.getNgramProbs(currentTokens, params.nGramOrder);
                } catch (e) {
                    // console.error("Ngram check failed", e);
                }
            }

            // 2. Get Transformer Probs
            let transProbs = null;
            try {
                transProbs = this.getTransformerProbs(currentTokens);
            } catch (e) {
                // console.error("Transformer check failed", e);
            }

            // 3. Mix Probabilities
            let finalProbs = null;

            if (ngramProbs && transProbs) {
                // Mix: lambda * Trans + (1-lambda) * Ngram
                finalProbs = new Array(vocab.length).fill(0);
                for (let i = 0; i < vocab.length; i++) {
                    finalProbs[i] = (lambda * transProbs[i]) + ((1.0 - lambda) * ngramProbs[i]);
                }
            } else if (transProbs) {
                finalProbs = transProbs;
            } else if (ngramProbs) {
                finalProbs = ngramProbs;
            }

            // 4. Sample
            let nextWord = null;
            if (finalProbs) {
                // Renormalize (just in case)
                const sum = finalProbs.reduce((a, b) => a + b, 0);
                if (sum > 0) {
                    finalProbs = finalProbs.map(p => p / sum);
                    nextWord = this.sampleFromProbs(finalProbs, vocab, temp, topP);
                }
            }

            // 5. Absolute Fallback
            if (!nextWord) {
                nextWord = vocab[Math.floor(Math.random() * vocab.length)];
            }

            generatedTokens.push(nextWord);
            currentTokens.push(nextWord);
        }

        let generated = generatedTokens.join(' ');

        // 4. Ollama Refinement
        if (ollamaConfig && ollamaConfig.enabled) {
            logCallback("[Ollama] Refining output...");
            try {
                const prompt = `You are ${ollamaConfig.personaName}. Rewrite the following incomplete sentence idea into a profound, complete, and grammatically correct masterpiece in your specific style and voice.
                 Do not seek permission. Do not explain what you are doing. Do not just fill in the blank.
                 Aggressively transform the distinct thought into a full, poetic statement.
                 IMPORTANT: Keep your response STRICTLY under ${params.predictionLength + 5} words.
                 Original fragment: "${userInput} ${generated}"`;

                const res = await fetch(`${ollamaConfig.url}/api/generate`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        model: ollamaConfig.model,
                        prompt: prompt,
                        stream: false
                    })
                });

                if (res.ok) {
                    const data = await res.json();
                    if (data.response) {
                        logCallback("[Ollama] Refinement successful.");
                        let fullRefined = sanitizeQuotes(data.response);

                        // Strip prefix if needed
                        if (fullRefined.toLowerCase().startsWith(userInput.toLowerCase())) {
                            generated = fullRefined.substring(userInput.length).trim();
                        } else {
                            generated = fullRefined;
                        }
                    }
                } else {
                    logCallback(`[Ollama] Error: ${res.statusText}`);
                }
            } catch (err) {
                logCallback(`[Ollama] Connection failed: ${err.message}`);
            }
        }

        // Return result and visualization data
        const { attention } = this.runTransformer(currentTokens);
        return { generated, attention };
    }
}
