# LLM Inference Engine

A lightweight LLM inference and serving system built to explore the internal mechanisms of Large Language Model execution and optimization.

## Overview

Large Language Models require efficient inference systems to generate responses with low latency and optimal resource utilization. This project focuses on understanding and implementing the core components of an LLM inference engine rather than relying entirely on existing high-level inference APIs.

The system is being developed around **Qwen2.5-0.5B-Instruct**, with an emphasis on autoregressive generation, memory optimization, request handling, and inference performance.

The objective is to develop a functional inference pipeline while gaining practical experience with the systems engineering concepts behind modern LLM serving frameworks.

## Key Objectives

- Understand the internal workflow of transformer-based LLM inference.
- Implement autoregressive token generation without relying on the high-level `generate()` API.
- Understand and implement the prefill and decode stages.
- Explore KV caching to reduce redundant attention computations.
- Develop an inference API using FastAPI.
- Implement request handling, asynchronous execution, and response streaming.
- Explore static and continuous batching for efficient request processing.
- Benchmark inference performance using latency, throughput, token generation speed, and GPU memory consumption.
- Compare the implementation with established inference frameworks such as vLLM.

## System Architecture

The proposed inference pipeline consists of the following components:

```text
             Client Request
                   |
                   v
              FastAPI Server
                   |
                   v
              Request Queue
                   |
                   v
              Tokenization
                   |
                   v
           Inference Scheduler
                   |
                   v
             Model Execution
                   |
             +-----+-----+
             |           |
             v           v
           Prefill     Decode
             |           |
             +-----+-----+
                   |
                   v
                KV Cache
                   |
                   v
           Token Generation
                   |
                   v
            Detokenization
                   |
                   v
           Streaming Response
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Base Model | Qwen2.5-0.5B-Instruct |
| Deep Learning Framework | PyTorch |
| Model Integration | Hugging Face Transformers |
| Model Precision | FP16 |
| Development Environment | Google Colab |
| API Framework | FastAPI |
| Asynchronous Processing | Python asyncio |
| Version Control | Git and GitHub |
| Containerization | Docker |

## Core Technical Areas

### Autoregressive Generation

Implement the token-by-token generation process by obtaining model logits, selecting the next token, and feeding it back into the model until generation is complete.

### Prefill and Decode

Study the two stages of LLM inference. Prefill processes the input prompt, while decode generates subsequent tokens using previously computed attention states.

### KV Cache

Implement key-value caching to reuse attention computations across generation steps, reducing redundant computation and improving decoding efficiency.

### Request Management and Batching

Explore request queues, asynchronous execution, static batching, and continuous batching to improve resource utilization when handling multiple inference requests.

### Performance Benchmarking

Evaluate the inference system using:

- Time to First Token (TTFT)
- Tokens per second
- End-to-end latency
- Request throughput
- P95 latency
- Peak GPU memory consumption

Compare different implementation strategies to understand their impact on inference performance.

## Project Structure

```text
llm-inference-engine/
│
├── notebooks/
│   └── day-00-environment-setup.ipynb
│
├── model/
├── inference/
├── serving/
├── batching/
├── benchmarks/
├── tests/
├── results/
│
├── requirements.txt
├── Dockerfile
├── .gitignore
└── README.md
```

## Expected Outcome

The project aims to deliver a lightweight inference engine capable of:

1. Loading and executing an open-source language model.
2. Performing manual autoregressive text generation.
3. Managing attention states through KV caching.
4. Serving inference requests through a REST API.
5. Streaming generated responses.
6. Processing multiple requests through batching and scheduling.
7. Measuring and analyzing inference performance.
8. Comparing results against an established inference framework such as vLLM.

## Scope

The focus is on inference engineering rather than training a transformer model from scratch. The existing pretrained model will be used to explore the execution pipeline, memory management, serving architecture, and performance optimization.

## Development Environment

Development and initial experimentation are performed using Google Colab with GPU acceleration where available. The model and supporting dependencies are managed through PyTorch and Hugging Face Transformers.

**Project Status:** Under Development