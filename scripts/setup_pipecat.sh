#!/bin/bash

# Setup script for using pipecat as a git submodule

set -e

# Get the project root directory (parent of scripts)
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
DOGRAH_DIR="$(dirname "$SCRIPT_DIR")"

cd "$DOGRAH_DIR"

echo "Setting up pipecat as a git submodule..."

# Initialize and update submodules
echo "Initializing git submodules..."
git submodule update --init --recursive

# Install other requirements first so pipecat submodule wins any version conflicts
echo "Installing dograh API requirements..."
pip install -c api/requirements.lock -r api/requirements.txt

# Install pipecat from submodule last so it overrides any pipecat-ai pulled in by dependencies
echo "Installing pipecat dependencies..."
pip install -c api/requirements.lock -e ./pipecat[cartesia,deepgram,openai,elevenlabs,groq,google,azure,sarvam,soundfile,silero,webrtc,speechmatics,openrouter,camb,mcp,inworld,smallest,aws-nova-sonic]

echo "Setup complete! Pipecat is now available as a git submodule."
