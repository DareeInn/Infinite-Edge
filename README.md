# Infinite Edge: Profiling a Local AI Assistant Across Two Devices

**Author:** Darin Ward
**University:** Georgia State University
**Program:** M.S. Computer Science
**Semester:** Fall 2026

## Project Overview

Infinite Edge is a research project that explores the performance and feasibility of running local AI models on devices with different hardware capabilities.

My goal was to understand how model size, quantization, CPU threading, and hardware acceleration affect local AI inference. This research serves as a foundation for developing my own local AI assistant in the future.

## Hardware

- MacBook Air M4 with 16 GB unified memory
- Raspberry Pi 3 Model B+
- Raspberry Pi OS, ARMv7
- llama.cpp inference framework

## Models Tested

- SmolLM2-135M-Instruct
- SmolLM2-360M-Instruct
- TinyLlama-1.1B-Chat-v1.0
- Qwen2.5-3B-Instruct

The primary comparison uses Q4_K_M quantization. An additional Q8_0 experiment was conducted using SmolLM2-360M.

## Repository Structure

- scripts/ - Python visualization scripts
- results/ - Experimental CSV files and logs
- graphs/ - Generated research visualizations

Model weights and virtual environments are excluded.

## Experimental Methodology

The primary CPU benchmarks used:

- 128 prompt tokens
- 64 generated tokens
- 4 CPU threads
- 3 repetitions
- GPU offloading disabled

Additional experiments examined CPU thread scaling, GPU offloading, quantization, memory usage, and example model responses.

## Primary Results

Generation throughput in tokens per second:

| Model | MacBook Air M4 | Raspberry Pi 3B+ |
|---|---:|---:|
| SmolLM2-135M | 471.75 | 7.17 |
| SmolLM2-360M | 182.93 | 3.02 |
| TinyLlama-1.1B | 96.72 | 1.34 |
| Qwen2.5-3B | 31.89 | Not tested |

Qwen2.5-3B was not benchmarked on the Raspberry Pi because of its memory constraints.

## Benchmark Reproduction

Install Git, CMake, Python 3, and a compatible C/C++ compiler.

The original llama.cpp build revisions were:

- MacBook: b1b770d90
- Raspberry Pi: 5297534

Clone llama.cpp:

    git clone https://github.com/ggml-org/llama.cpp.git
    cd llama.cpp

Check out the appropriate revision if available, then build:

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build --target llama-bench -j 2

Build configuration may require platform-specific adjustments.

Download compatible GGUF model weights from:

- https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF
- https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF
- https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF
- https://huggingface.co/bartowski/Qwen2.5-3B-Instruct-GGUF

Run a CPU benchmark using the appropriate local model path:

    ./build/bin/llama-bench -m /path/to/model.gguf -t 4 -p 128 -n 64 -r 3 -ngl 0 -o csv

For the MacBook GPU-offloading experiment, use -ngl 99 with a compatible Metal-enabled build.

For thread scaling, repeat the CPU benchmark with 1, 2, 4, 6, 8, and 10 threads on the MacBook.

## Python Environment

From the Infinite Edge repository directory:

    python3 -m venv .venv
    source .venv/bin/activate
    python3 -m pip install -r requirements.txt

The scripts directory contains the original visualization implementations. The graphs directory contains the generated experimental figures.

## Live Demonstration

The December 7, 2026 demonstration used SmolLM2-135M on the Raspberry Pi with 16 prompt tokens, 8 generated tokens, 4 CPU threads, and one repetition.

Final demonstration measurements:

- Prompt processing: 11.31 tokens per second
- Text generation: 7.52 tokens per second

These short demonstration results are separate from the primary research benchmarks.

## Limitations

The devices have different CPU architectures, memory capacities, and llama.cpp builds. Raspberry Pi power and throttling conditions may have affected performance.

The project measures inference throughput and selected resource characteristics. It does not establish comprehensive model accuracy or energy consumption.

Personal directory paths in the published CSV files have been sanitized without intentionally changing benchmark measurements.

## Conclusion

The results demonstrate that smaller quantized AI models can run locally on resource-constrained hardware. However, hardware capabilities and model selection significantly affect the responsiveness of a local AI assistant.
