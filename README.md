muiLLM (Machine Ultra Instinct LLM) is an experimental Python library for fast inference on AMD MI GPUs.
We are on a journey to reach 1000+ tokens/s for inference at batch size 1 on MI300x (on Mistral 7b).

It works by replacing the implementation of HuggingFace Transformers layers to reach higher performance.

It has currently been tested on:
* AMD MI100 GPUs
* AMD MI300x GPUs

(MI250x GPUs probably work as well, but have not been tested.)

The library being experimental means that there is probably quite some bugs lurking in there, but speed results should be representative.

## Supported models

Currently, the supported models (i.e. with most/all of their layers optimized) are:
* [Mistral 7b instruct v0.2](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2)
* [Meta Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)
* [Meta Llama-3.3-70B-Instruct](https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct)
* [Meta Llama-4-Scout-17B-16E](https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E)

More to come!

## Optimizations

The following optimizations are already implemented:
* optimized linear layers with faster GEMV
* fused QKV
* fused MLP (Gate/Up + SiLU)
* fused MoE MLP (Gate/Up + SiLU, top-K sigmoid)
* fused residuals in linear layers
* fused RMSNorm in linear layers
* fused ROPE with write out in static/dynamic cache
* experimental support for int8 RTN
* flash decoding for attention computations
* reduced CPU/GPU synchronizations due to attention mask checks
* reduced CPU/GPU synchronizations during sampling
* static cache support
* sliding cache support
* reduced CPU overhead by using C++ modules instead of Python

* tensor parallelism support (still being improved):
    * sharded linear, mlp, attention layers
    * custom low-latency fused GEMV-all-reduce: ~5us latency for 8 MI300x GPUs

Future optimizations (by order of likely implementation):
* fp8 support
* further improvements to linear/fused MLP to reach higher memory bandwidth
* layer interleaving

## Performance numbers

The numbers are changing at every commit, try it out by yourself!

But if you can't, here are approximate performance numbers on a small prompt, generating 256 tokens:
* Llama 3 8B, fp16 on 1x MI300x: 210 tokens/s/user
* Llama 3 8B, fp16 on 4x MI300x: 420 tokens/s/user
* Llama 4 Scout, bf16 on 4x MI300x: 190 tokens/s/user

TODO: MI100 results, comparison to Nvidia TensorRT, HuggingFace stock + compiled stock performance

## Installation

### ROCm and Pytorch compatitbility

ROCm 10.1 and Pytorch 2.16 (for ROCM 10.2) were checked to work well.

To avoid Pytorch not finding some ROCm library headers, make sure to set environment variables properly.
For example:

```bash
export ROCM_HOME=/opt/rocm/core-10.1
export ROCM_PATH=$ROCM_HOME
export PATH=$ROCM_HOME/bin:$PATH
```

### Installation from source

The library has to be installed from source.

Before doing so, Pytorch for ROCM has to be installed first.

Please refer to the [Pytorch website](https://pytorch.org/get-started/locally/) for how to install pytorch for ROCm.

To make the building process faster, make sure you have ninja installed as well:

```shell
pip install ninja
```

First clone the repository:

```shell
git clone https://github.com/Epliz/muiLLM.git
```

go to the directory of the cloned repository:

```shell
cd muiLLM
```

And install the library (creating a virtual environment beforehand is recommended):

```shell
pip install --upgrade build
pip install wheel

pip install -e . --no-build-isolation --build-temp ./temp/ -v
```

To install optional dependencies required for the OpenAI-compatible FastAPI server:

```shell
pip install -e .[server] --no-build-isolation
```

To build a wheel file and install it:
```shell
python -m build --no-isolation && pip install ./dist/muillm-0.0.1-cp310-cp310-linux_x86_64.whl
```

Then you can run the tests, or one of the examples.

The compilation can be accelerated by specifying for what GPU architecture you want to build instead of the default which is to compile for all supported targets.
To do so, you can specify the `PYTORCH_ROCM_ARCH` environment variable, for example specifying `PYTORCH_ROCM_ARCH="gfx908,gfx942"` to compile only for MI100 and MI300.

To build and save temporary compiler files (for debugging):
```shell
MUILLM_KEEP_TEMPS=1 python setup.py build_ext --inplace --build-temp ./temp/ -v
```

## Tests

To run the tests, you will need `pytest-forked`:
```shell
pip install pytest-forked
```

And you can run them with:
```shell
pytest --forked ./tests
```

## Server

The repository includes a FastAPI-based OpenAI chat completion compatible server.

Start it with:

```shell
python -m muillm.server.server \
    --model-path mistralai/Mistral-7B-Instruct-v0.2 \
    --served-model-id mistral-7b-instruct
```

Health check endpoint:

```shell
curl http://127.0.0.1:8000/healthz
```

Chat completion endpoint:

```shell
curl http://127.0.0.1:8000/v1/chat/completions \
    -H "content-type: application/json" \
    -d '{
        "model": "mistral-7b-instruct",
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Say hello in one sentence."}
        ],
        "max_tokens": 64,
        "temperature": 0.7,
        "top_p": 1.0,
        "stream": false
    }'
```

## Examples

Some examples are available in the [examples](examples/) folder

* [examples/mistral7b.py](examples/mistral7b.py) an example of how to use muiLLM on the HuggingFace Transformers Mistral 7b model, in batch size 1 scenario.
* [examples/mistral7b_batched.py](examples/mistral7b_batched.py) an example of how to use muiLLM on the HuggingFace Transformers Mistral 7b model, in batched inference scenario.
* [examples/tp_mistral7b.py](examples/tp_mistral7b.py) an example of how to use tensor parallelism with muiLLM on the HuggingFace Transformers Mistral 7b model, in batch size 1 scenario.
* [examples/tp_mistral7b_batched.py](examples/tp_mistral7b_batched.py) an example of how to use tensor parallelism with muiLLM on the HuggingFace Transformers Mistral 7b model, in batched inference scenario.

There are other examples in that folder, among which for LLama 3.

## Troubleshooting

The tensor parallelism support either uses peer-to-peer memory transfers, or staged-CPU-buffers to do the collective operations.

For peer-to-peer to work, you will need to make sure that ACS is disabled. You can use the script in the [AMD documentation](https://dcgpu.docs.amd.com/projects/gpu-cluster-networking/en/develop/how-to/single-node-config.html#configuration-scripts).

For staged-CPU-buffers to work, you will need to make sure that your limit for locked memory (`ulimit -l`) is high enough.