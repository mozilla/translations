import os

from metaflow import (
    FlowSpec,
    Parameter,
    step,
    pypi,
    project,
    Config,
)

# pylint: disable=import-error

GCS_PROJECT_NAME = "moz-fx-dev-releng"
GCS_BUCKET_NAME = "releng-translations-dev"
DATA_STORAGE_PATH = "data/llm/en-%s/%s/%s/%s"
PYTHON_VERSION = "3.10.8"


@project(name="llmaat")
class LlmRunRemoteFlow(FlowSpec):
    """
    Translates a monolingual corpus like llm_run_flow.py, but with an LLM served on Together AI.

    All steps run on the local machine, without Kubernetes and GPUs. There is no QE reranking,
    so only one candidate per line is supported ("n": 1).

    How to run (see llm_eval_remote_flow.py for the setup):
        python llm_run_remote_flow.py \
            --environment=pypi --config config ./configs/config.together.hymt3-run.json \
            run --experiment speed-test --lang hu_HU --lines 20000 --part_size 5000 \
            --concurrency 64,128,256,512 --max-workers 1

    --max-workers is the number of parts to translate simultaneously, each one is a separate
    process that sends --concurrency requests. One process can't send more than several hundred
    requests per second, so to load the server more increase --max-workers, not --concurrency:
        --part_size 2500 --concurrency 64 --max-workers 8
    """

    config = Config("config", default="./configs/config.together.hymt3-run.json")

    model_name = Parameter(
        "model",
        help="Model ID",
        type=str,
        default="hy-mt3-30b-a3b-fp8-together",
    )

    experiment = Parameter("experiment", help="Experiment id", type=str, required=True)

    size = Parameter(
        "data_size",
        help="Size of the dataset: 1,10 or 50 million",
        type=int,
        default=1,
    )

    lines = Parameter(
        "lines",
        help="Translate only the first N lines of the dataset. 0 means all",
        type=int,
        default=0,
    )

    lang = Parameter("lang", help="Translate to this language", type=str, required=True)

    part_size = Parameter("part_size", help="Size of each data partition", type=int, default=50000)

    concurrency = Parameter(
        "concurrency",
        help="Number of simultaneous requests, overrides the config. "
        "A comma-separated list assigns a different value to each part to compare speed",
        type=str,
        default="",
    )

    upload = Parameter(
        "upload",
        help="Upload the result to GCS, requires write access to the bucket",
        type=bool,
        default=False,
    )

    @pypi(
        python=PYTHON_VERSION,
        packages={"google-cloud-storage": "2.19.0", "zstandard": "0.22.0", "toolz": "1.0.0"},
    )
    @step
    def start(self):
        import io
        from itertools import islice

        import toolz
        import zstandard
        from google.cloud import storage

        if not os.getenv("TOGETHER_API_KEY"):
            raise ValueError("Environment variable TOGETHER_API_KEY is not set")
        if self.config.decoding.get("n", 1) != 1:
            raise ValueError("QE reranking is not supported, set n to 1 in the config")

        data_path = f"data/mono-llm/diverse_sample.{self.size}M.en.zst"
        print(f"Reading gs://{GCS_BUCKET_NAME}/{data_path}")
        # bucket() doesn't send a request, unlike get_bucket() that requires extra permissions
        blob = storage.Client(project=GCS_PROJECT_NAME).bucket(GCS_BUCKET_NAME).blob(data_path)
        # Stream to not download the whole file when only the first lines are needed
        with blob.open("rb") as compressed:
            reader = zstandard.ZstdDecompressor().stream_reader(
                compressed, read_across_frames=True
            )
            stripped = (line.strip() for line in io.TextIOWrapper(reader, encoding="utf-8"))
            lines = list(islice((line for line in stripped if line), self.lines or None))

        concurrencies = [int(value) for value in self.concurrency.split(",") if value] or [
            self.config.concurrency
        ]
        self.parts = [
            (concurrencies[i % len(concurrencies)], list(part))
            for i, part in enumerate(toolz.partition_all(self.part_size, lines))
        ]
        print(f"Lines: {len(lines)}, parts: {len(self.parts)}")
        self.next(self.decode, foreach="parts")

    @pypi(
        python=PYTHON_VERSION,
        packages={"openai": "3.76.1", "tqdm": "4.67.1", "toolz": "1.0.0"},
    )
    @step
    def decode(self):
        import time
        from statistics import quantiles

        from llm_runner import Runner

        concurrency, self.source = self.input
        params = {**dict(self.config), "concurrency": concurrency}
        runner = Runner(self.model_name)
        runner.create(runner.get_repo(self.lang), params=params)

        print(f"Translating {len(self.source)} lines, concurrency: {concurrency}")
        self.start_time = time.time()
        self.translations = runner.translate(
            self.source, from_lang="en_US", to_lang=self.lang, params=params
        )
        self.end_time = time.time()
        time_sec = self.end_time - self.start_time

        latencies, tokens = zip(*runner.model.request_stats)
        percentiles = quantiles(latencies, n=100, method="inclusive") if len(latencies) > 1 else []
        self.stats = {
            "concurrency": concurrency,
            "lines": len(self.source),
            "time_sec": round(time_sec, 1),
            "lines/sec": round(len(self.source) / time_sec, 1),
            "output_tokens/sec": round(sum(tokens) / time_sec),
            "latency_p50": round(percentiles[49], 2) if percentiles else None,
            "latency_p95": round(percentiles[94], 2) if percentiles else None,
            "empty": self.translations.count(""),
        }
        print(self.stats)
        self.next(self.join)

    @pypi(python=PYTHON_VERSION, packages={"mozmlops": "0.1.4", "zstandard": "0.22.0"})
    @step
    def join(self, inputs):
        # the inputs are in the same order as the parts
        self.source = [line for input in inputs for line in input.source]
        self.translations = [line for input in inputs for line in input.translations]
        self.stats = [input.stats for input in inputs]
        # Overall speed, the parts can be translated in parallel
        self.total_sec = max(i.end_time for i in inputs) - min(i.start_time for i in inputs)

        if self.upload:
            import zstandard
            from mozmlops.cloud_storage_api_client import CloudStorageAPIClient

            storage_client = CloudStorageAPIClient(
                project_name=GCS_PROJECT_NAME, bucket_name=GCS_BUCKET_NAME
            )
            for lines, suffix in ((self.source, "en"), (self.translations, self.lang)):
                storage_client.store(
                    data=zstandard.ZstdCompressor().compress("\n".join(lines).encode()),
                    storage_path=DATA_STORAGE_PATH
                    % (
                        self.lang,
                        self.model_name,
                        self.experiment,
                        f"diverse_sample.{self.size}M.{suffix}.zst",
                    ),
                )

        self.next(self.end)

    @step
    def end(self):
        columns = list(self.stats[0])
        print(" | ".join(columns))
        for stats in self.stats:
            print(" | ".join(str(stats[column]).rjust(len(column)) for column in columns))
        lines = len(self.translations)
        print(
            f"Total: {lines} lines, {self.total_sec:.1f} sec, {lines / self.total_sec:.1f} lines/sec"
        )


if __name__ == "__main__":
    LlmRunRemoteFlow()
