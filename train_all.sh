#!/bin/bash
set -e # Exit on error

echo "==========================================="
echo "Training Marcus Aurelius Model (data.txt)"
echo "==========================================="
node build-model.js data.txt marcus-model.json

echo ""
echo "==========================================="
echo "Training Batman Model (batman_style_slm_training.txt)"
echo "==========================================="
node build-model.js batman_style_slm_training.txt batman-model.json

echo ""
echo "==========================================="
echo "Training Newton Model (newton_method_formal_dataset.txt)"
echo "==========================================="
node build-model.js newton_method_formal_dataset.txt newton-model.json

echo ""
echo "All models trained successfully!"
