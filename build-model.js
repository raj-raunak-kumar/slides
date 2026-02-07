#!/usr/bin/env node
/**
 * Builds an n-gram language model AND trains a Tiny Transformer from data.txt.
 * Outputs marcus-model.json.
 * 
 * Powered by TensorFlow.js (Node) for real backpropagation.
 * Config: 6 Layers, 6 Heads.
 */

import fs from 'fs';
import path from 'path';
import tf from '@tensorflow/tfjs-node';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const INPUT_FILE = process.argv[2];
const OUTPUT_FILE = process.argv[3];

if (!INPUT_FILE || !OUTPUT_FILE) {
  const defaultInput = 'isp.txt';
  const defaultOutput = 'marcus-model.json';

  if (fs.existsSync(path.join(__dirname, defaultInput))) {
    console.log(`Using default input: ${defaultInput}`);
    process.argv[2] = defaultInput;
    process.argv[3] = defaultOutput;
  } else {
    console.log('Usage: node build-model.js <input.txt> <output.json>');
    process.exit(1);
  }
}

const INPUT = path.join(__dirname, process.argv[2] || 'isp.txt');
const OUTPUT = path.join(__dirname, process.argv[3] || 'marcus-model.json');

// --- Config ---
const MAX_VOCAB = 2000;
const D_MODEL = 64; // 8 heads * 8 dim per head
const NUM_HEADS = 8;
const NUM_LAYERS = 8;
const D_HEAD = D_MODEL / NUM_HEADS;
const CONTEXT_SIZE = 16;
const EPOCHS = 40; // More epochs for real training
const LEARNING_RATE = 0.0005;
const BATCH_SIZE = 32;


// --- LayerNorm Helper ---
class LayerNorm {
  constructor(dModel) {
    this.gamma = tf.variable(tf.ones([dModel]));
    this.beta = tf.variable(tf.zeros([dModel]));
    this.epsilon = 1e-6;
  }

  call(x) {
    return tf.tidy(() => {
      const mean = x.mean(-1, true);
      const variance = x.sub(mean).square().mean(-1, true);
      const std = variance.add(this.epsilon).sqrt();
      const norm = x.sub(mean).div(std);
      return norm.mul(this.gamma).add(this.beta);
    });
  }
}

class TinyTransformer {
  constructor(vocabSize, dModel, ctxSize, nHeads, nLayers) {
    this.vocabSize = vocabSize;
    this.dModel = dModel;
    this.ctxSize = ctxSize;
    this.nHeads = nHeads;
    this.nLayers = nLayers;
    this.dHead = dModel / nHeads;

    // Weights
    this.wEmb = tf.variable(tf.randomNormal([vocabSize, dModel], 0, 0.02));
    this.wPos = tf.variable(tf.randomNormal([ctxSize, dModel], 0, 0.02));

    this.layers = [];
    for (let i = 0; i < nLayers; i++) {
      const heads = [];
      for (let h = 0; h < nHeads; h++) {
        heads.push({
          wQ: tf.variable(tf.randomNormal([dModel, this.dHead], 0, 0.02)),
          wK: tf.variable(tf.randomNormal([dModel, this.dHead], 0, 0.02)),
          wV: tf.variable(tf.randomNormal([dModel, this.dHead], 0, 0.02)),
        });
      }
      this.layers.push({
        heads,
        wO: tf.variable(tf.randomNormal([dModel, dModel], 0, 0.02)),
        w1: tf.variable(tf.randomNormal([dModel, dModel * 4], 0, 0.02)), // FFN expansion usually 4x
        b1: tf.variable(tf.zeros([dModel * 4])),
        w2: tf.variable(tf.randomNormal([dModel * 4, dModel], 0, 0.02)),
        b2: tf.variable(tf.zeros([dModel])),
        ln1: new LayerNorm(dModel), // Pre-Attention
        ln2: new LayerNorm(dModel)  // Pre-FFN
      });
    }
    this.lnFinal = new LayerNorm(dModel); // Pre-Unembed
  }

  // Returns logits [BATCH, SEQ_LEN, VOCAB]
  call(indices) {
    return tf.tidy(() => {
      const batchSize = indices.shape[0];
      const seqLen = indices.shape[1];

      // 1. Embedding
      let x = this.wEmb.gather(indices); // [B, T, D]
      const pos = this.wPos.slice([0, 0], [seqLen, this.dModel]);
      x = x.add(pos); // Broadcast add

      // 2. Layers (Pre-LN)
      for (const layer of this.layers) {
        // --- Block 1: Attention ---
        const norm1 = layer.ln1.call(x);

        // Multi-head Attention on norm1
        const xFlatLayer = norm1.reshape([-1, this.dModel]); // [B*T, D]
        const headOutputs = [];

        for (const head of layer.heads) {
          const q = xFlatLayer.matMul(head.wQ).reshape([batchSize, seqLen, this.dHead]);
          const k = xFlatLayer.matMul(head.wK).reshape([batchSize, seqLen, this.dHead]);
          const v = xFlatLayer.matMul(head.wV).reshape([batchSize, seqLen, this.dHead]);

          const kt = k.transpose([0, 2, 1]);
          let scores = q.matMul(kt).div(Math.sqrt(this.dHead));

          const mask = tf.linalg.bandPart(tf.ones([seqLen, seqLen]), -1, 0);
          const casualMask = mask.sub(1).mul(1e9);
          scores = scores.add(casualMask); // [B, T, T]

          const attnWeights = tf.softmax(scores);
          headOutputs.push(attnWeights.matMul(v)); // [B, T, dHead]
        }

        const concatUser = tf.concat(headOutputs, 2); // [B, T, D]
        const concatFlat = concatUser.reshape([-1, this.dModel]);
        const attnOut = concatFlat.matMul(layer.wO).reshape([batchSize, seqLen, this.dModel]);

        // Residual 1
        x = x.add(attnOut);

        // --- Block 2: FFN ---
        const norm2 = layer.ln2.call(x);
        const xFlatFFN = norm2.reshape([-1, this.dModel]);

        let ffn = xFlatFFN.matMul(layer.w1).add(layer.b1).relu(); // [B*T, 4D]
        ffn = ffn.matMul(layer.w2).add(layer.b2); // [B*T, D]
        const ffnOut = ffn.reshape([batchSize, seqLen, this.dModel]);

        // Residual 2
        x = x.add(ffnOut);
      }

      // 3. Final Norm & Unembedding
      x = this.lnFinal.call(x);

      const xFlat = x.reshape([-1, this.dModel]);
      const logitsFlat = xFlat.matMul(this.wEmb, false, true); // Tied Embeddings [B*T, V]
      const logits = logitsFlat.reshape([batchSize, seqLen, this.vocabSize]);
      return logits;
    });
  }

  trainStep(indices, targets, optimizer) {
    return optimizer.minimize(() => {
      const logits = this.call(indices);
      const loss = tf.losses.softmaxCrossEntropy(tf.oneHot(targets, this.vocabSize), logits);
      return loss;
    }, true);
  }
}


// --- Main Process ---

console.log('Reading', INPUT);
if (!fs.existsSync(INPUT)) {
  console.error(`Input file not found: ${INPUT}`);
  process.exit(1);
}
const raw = fs.readFileSync(INPUT, 'utf8');

function tokenize(text) {
  return text.toLowerCase().replace(/[^\w\s']/g, ' ').split(/\s+/).filter(Boolean);
}
const tokens = tokenize(raw);
console.log(`Total tokens: ${tokens.length}`);

// Build Vocab
const counts = {};
tokens.forEach(t => counts[t] = (counts[t] || 0) + 1);
const sortedVocab = Object.entries(counts).sort((a, b) => b[1] - a[1]).slice(0, MAX_VOCAB).map(x => x[0]);
const vocabMap = new Map(sortedVocab.map((t, i) => [t, i]));
console.log(`Vocab size: ${sortedVocab.length}`);

// N-Grams (Legacy support)
const bigrams = {};
const trigrams = {};
for (let i = 0; i < tokens.length - 1; i++) {
  const a = tokens[i], b = tokens[i + 1];
  if (vocabMap.has(a) && vocabMap.has(b)) {
    const ai = vocabMap.get(a), bi = vocabMap.get(b);
    if (!bigrams[ai]) bigrams[ai] = {};
    bigrams[ai][bi] = (bigrams[ai][bi] || 0) + 1;
  }
  if (i < tokens.length - 2) {
    const c = tokens[i + 2];
    if (vocabMap.has(a) && vocabMap.has(b) && vocabMap.has(c)) {
      const key = `${vocabMap.get(a)} ${vocabMap.get(b)}`;
      const ci = vocabMap.get(c);
      if (!trigrams[key]) trigrams[key] = {};
      trigrams[key][ci] = (trigrams[key][ci] || 0) + 1;
    }
  }
}

// Convert data to tensor format
const tokenIds = tokens.map(t => vocabMap.get(t)).filter(x => x !== undefined);
const sequences = [];
const targets = [];
for (let i = 0; i < tokenIds.length - CONTEXT_SIZE - 1; i += 1) { // Stride 1 for more data
  sequences.push(tokenIds.slice(i, i + CONTEXT_SIZE));
  targets.push(tokenIds.slice(i + 1, i + CONTEXT_SIZE + 1));
}

// Shuffle and batch
const datasetSize = sequences.length;
console.log(`Dataset examples: ${datasetSize}`);
const indices = tf.util.createShuffledIndices(datasetSize);

async function train() {
  console.log(`Initializing Transformer (${NUM_LAYERS} Layers, ${NUM_HEADS} Heads)...`);
  const model = new TinyTransformer(sortedVocab.length, D_MODEL, CONTEXT_SIZE, NUM_HEADS, NUM_LAYERS);
  const optimizer = tf.train.adam(LEARNING_RATE);

  console.log('Training with TensorFlow.js Node...');
  const start = Date.now();

  const xsAll = tf.tensor2d(sequences, [datasetSize, CONTEXT_SIZE], 'int32');
  const ysAll = tf.tensor2d(targets, [datasetSize, CONTEXT_SIZE], 'int32');

  for (let ep = 0; ep < EPOCHS; ep++) {
    let totalLoss = 0;
    let batches = 0;

    // Limit data for speed in this demo if needed, but TFJS Node is fast enough for small data
    const limit = Math.min(datasetSize, 5000);

    for (let i = 0; i < limit; i += BATCH_SIZE) {
      const end = Math.min(i + BATCH_SIZE, limit);
      const batchSize = end - i;
      if (batchSize === 0) break;

      tf.tidy(() => {
        const batchIndices = indices.slice(i, end); // Use shuffled order if we implemented real shuffle, for now simple slice
        // Actually `indices` above is just an array, used to pick from xsAll
        // Let's just slice directly for simplicity to avoid tensor index overhead
        const batchX = xsAll.slice([i, 0], [batchSize, CONTEXT_SIZE]);
        const batchY = ysAll.slice([i, 0], [batchSize, CONTEXT_SIZE]);

        const loss = model.trainStep(batchX, batchY, optimizer);
        totalLoss += loss.dataSync()[0];
      });
      batches++;
      if (batches % 100 === 0) process.stdout.write('.');
    }
    console.log(`\nEpoch ${ep}: Avg Loss ${(totalLoss / batches).toFixed(4)}`);
  }

  console.log(`Training done in ${(Date.now() - start) / 1000}s`);

  // Serialize
  console.log("Serializing weights...");

  // Helper to get array from variable
  const getVal = (v) => v.arraySync();

  const outputData = {
    vocab: sortedVocab,
    bigrams,
    trigrams,
    config: {
      dModel: D_MODEL,
      heads: NUM_HEADS,
      layers: NUM_LAYERS
    },
    embeddings: (() => {
      const wEmbArr = getVal(model.wEmb);
      const map = {};
      sortedVocab.forEach((w, i) => {
        map[w] = wEmbArr[i];
      });
      return map;
    })(),
    transformerWeights: {
      layers: model.layers.map(l => ({
        heads: l.heads.map(h => ({
          Wq: getVal(h.wQ),
          Wk: getVal(h.wK),
          Wv: getVal(h.wV)
        })),
        Wo: getVal(l.wO),
        W1: getVal(l.w1),
        b1: getVal(l.b1),
        W2: getVal(l.w2),
        b2: getVal(l.b2),
        ln1_gamma: getVal(l.ln1.gamma),
        ln1_beta: getVal(l.ln1.beta),
        ln2_gamma: getVal(l.ln2.gamma),
        ln2_beta: getVal(l.ln2.beta)
      })),
      lnFinal_gamma: getVal(model.lnFinal.gamma),
      lnFinal_beta: getVal(model.lnFinal.beta),
      // Also export Positional Encoding if useful
      W_pos: getVal(model.wPos)
    },
    stats: {
      totalTokens: tokens.length,
      vocabSize: sortedVocab.length,
    }
  };

  fs.writeFileSync(OUTPUT, JSON.stringify(outputData), 'utf8');
  console.log('Saved to', OUTPUT);
}

train();
