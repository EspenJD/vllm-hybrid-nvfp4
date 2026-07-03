FROM vllm/vllm-openai:nightly
COPY . /opt/vllm-hybrid-nvfp4
RUN python3 -m pip install --no-deps --no-cache-dir /opt/vllm-hybrid-nvfp4
