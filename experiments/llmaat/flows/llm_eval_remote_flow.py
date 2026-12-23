import os

from metaflow import (
    FlowSpec,
    Parameter,
    card,
    current,
    step,
    pypi,
    project,
    Config,
)
from metaflow.cards import Markdown

# pylint: disable=import-error

GCS_PROJECT_NAME = "moz-fx-dev-releng"
GCS_BUCKET_NAME = "releng-translations-dev"
DATA_STORAGE_PATH = "data/llm-evals/wmt24pp/%s/en-%s/%s/translations.txt"
WANDB_PROJECT = "llm-evals"
PYTHON_VERSION = "3.10.8"
METRICX_PACKAGES = {
    "torch": "2.6.0",
    "transformers": "4.50.1",
    "sentencepiece": "0.2.0",
    "datasets": "3.4.1",
    "accelerate": "0.26.0",
    "protobuf": "4.25.8",
}


@project(name="llmaat")
class LlmEvalRemoteFlow(FlowSpec):
    """
    The same evaluation as in llm_eval_flow.py, but for an LLM served remotely on Together AI.

    All steps run on the local machine, without Kubernetes. Translation only sends HTTP requests,
    but the COMET and MetricX models still run here (CUDA, Apple GPU or CPU, whatever is available).

    How to run:
        pip install metaflow
        brew install micromamba
        gcloud auth application-default login
        export METAFLOW_PROFILE=local
        export TOGETHER_API_KEY=
        export WANDB_API_KEY=

        python llm_eval_remote_flow.py \
            --environment=pypi --config config ./configs/config.together.hymt3.json \
            run --experiment default --model hy-mt3-30b-a3b-fp8-together --max-workers 1
    """

    config = Config("config", default="./configs/config.together.hymt3.json")

    offline_wandb = Parameter(
        "offline",
        help="Do not connect to W&B",
        type=bool,
        default=False,
    )

    skip_upload = Parameter(
        "skip_upload",
        help="Do not upload translations to GCS",
        type=bool,
        default=False,
    )

    model_name = Parameter(
        "model",
        help="Model ID",
        type=str,
        default="hy-mt3-30b-a3b-fp8-together",
    )

    experiment = Parameter(
        "experiment",
        help="Experiment id",
        type=str,
        required=True,
    )

    metricx_size = Parameter(
        "metricx_size",
        help="MetricX model for the final evaluation: large (1.2B), xl (3.7B) or xxl (13B). "
        "Use xxl to compare to the other runs, it requires ~35GB of memory",
        type=str,
        default="xxl",
    )

    limit = Parameter(
        "limit",
        help="Evaluate only on the first N lines, for testing. 0 means all",
        type=int,
        default=0,
    )

    @step
    def start(self):
        # Fail early. The steps inherit the environment, so the keys are not saved by Metaflow
        required = ["TOGETHER_API_KEY"] + ([] if self.offline_wandb else ["WANDB_API_KEY"])
        missing = [name for name in required if not os.getenv(name)]
        if missing:
            raise ValueError(f"Environment variables are not set: {', '.join(missing)}")

        self.langs = self.config.langs
        self.next(self.load_data, foreach="langs")

    @pypi(python=PYTHON_VERSION, packages={"datasets": "3.4.1"})
    @step
    def load_data(self):
        from evals import load_data

        self.lang = self.input
        source, target = load_data(self.lang)
        if self.limit:
            source, target = source[: self.limit], target[: self.limit]
        self.data = (source, target)
        self.next(self.decode)

    @pypi(
        python=PYTHON_VERSION,
        packages={"openai": "3.76.1", "tqdm": "4.67.1", "toolz": "1.0.0"},
    )
    @step
    def decode(self):
        import time
        from llm_runner import Runner

        source_lines = self.data[0]
        params = dict(self.config)
        runner = Runner(self.model_name)
        runner.create(runner.get_repo(self.lang), params=params)

        start = time.monotonic()
        self.candidates = runner.translate(
            source_lines, from_lang="en_US", to_lang=self.lang, params=params
        )
        # Includes network latency and depends on "concurrency" in the config
        self.time_sec = time.monotonic() - start
        self.ex_num = len(source_lines)
        self.char_num = sum(len(line) for line in source_lines)
        print(f"Time: {self.time_sec:.1f} seconds")
        self.next(self.pick_best)

    @pypi(python=PYTHON_VERSION, packages=METRICX_PACKAGES)
    @step
    def pick_best(self):
        if self.config.decoding.get("n", 1) > 1:
            from evals import select_best

            print("Selecting best candidates with MetricX QE")
            self.translations, self.scores = select_best(
                self.data[0], self.candidates, model_size="large", batch_size=32
            )
        else:
            self.translations = self.candidates
        self.next(self.upload_to_gcs)

    @pypi(python=PYTHON_VERSION, packages={"mozmlops": "0.1.4"})
    @step
    def upload_to_gcs(self):
        if not self.skip_upload:
            from mozmlops.cloud_storage_api_client import CloudStorageAPIClient

            storage_client = CloudStorageAPIClient(
                project_name=GCS_PROJECT_NAME, bucket_name=GCS_BUCKET_NAME
            )
            # The scores do not depend on the upload and the translations are saved by Metaflow
            # anyway, so do not fail the run, for example if there is no write access to the bucket
            try:
                storage_client.store(
                    data="\n".join(self.translations).encode(),
                    storage_path=DATA_STORAGE_PATH % (self.model_name, self.lang, self.experiment),
                )
            except Exception as ex:
                print(f"WARNING: translations were NOT uploaded to GCS: {ex}")
        self.next(self.eval_comet)

    @pypi(
        python=PYTHON_VERSION,
        # setuptools provides pkg_resources for old torchmetrics
        packages={"unbabel-comet": "2.2.2", "torch": "2.6.0", "setuptools": "75.8.0"},
    )
    @step
    def eval_comet(self):
        import torch
        from evals import eval_comet

        self.comet_score = eval_comet(
            self.data[0],
            self.translations,
            self.data[1],
            gpus=1 if torch.cuda.is_available() else 0,
        )
        print(f"COMET score: {self.comet_score}")
        self.next(self.eval_metricx)

    @pypi(python=PYTHON_VERSION, packages=METRICX_PACKAGES)
    @step
    def eval_metricx(self):
        from evals import eval_metricx

        self.metricx_scores = eval_metricx(
            self.data[0],
            self.translations,
            self.data[1],
            model_size=self.metricx_size,
            batch_size=8,
        )
        print(f"MetricX scores: {self.metricx_scores}")
        self.next(self.join)

    @pypi(
        python=PYTHON_VERSION,
        packages={"mozmlops": "0.1.4"},
    )
    @card
    @step
    def join(self, inputs):
        import wandb

        # self.merge_artifacts(inputs, include=["comet_score"])
        self.scores = [input.comet_score for input in inputs]

        if not self.offline_wandb:
            print("Reporting results to W&B")
            tracking_run = wandb.init(
                project=WANDB_PROJECT,
                name=f"{self.model_name}_{self.experiment}",
                config=dict(self.config),
            )
            wandb_url = tracking_run.get_url()
            current.card.append(Markdown("# Weights & Biases"))
            current.card.append(Markdown(f"Your training run is tracked [here]({wandb_url})."))
            lang_metrics = {}
            for input in inputs:
                lang = input.lang
                # make compatible with earlier runs
                if lang == "ru_RU":
                    lang = "ru"
                comet_score = input.comet_score
                metricx_scores = input.metricx_scores
                speed_ls = input.ex_num / input.time_sec
                speed_cs = input.char_num / input.time_sec
                metrics = {
                    "COMET22": comet_score,
                    "lines/sec": speed_ls,
                    "char/sec": speed_cs,
                    "batch_size": self.config.batch_size,
                }
                metrics.update(metricx_scores)
                lang_metrics[lang] = metrics

            metric_langs = {}
            for lang, metrics in lang_metrics.items():
                for metric, val in metrics.items():
                    if metric not in metric_langs:
                        metric_langs[metric] = []
                    metric_langs[metric].append([f"en-{lang}", val])

            for metric_name, metric_values in metric_langs.items():
                title = f"wmt24++ {metric_name}"
                tracking_run.log(
                    {
                        title: wandb.plot.bar(
                            wandb.Table(
                                columns=["Lang", "Value"],
                                data=metric_values,
                            ),
                            "Lang",
                            "Value",
                            title=title,
                        )
                    }
                )

        self.next(self.end)

    @step
    def end(self):
        """
        This is the mandatory 'end' step: it prints some helpful information
        to access the model and the used dataset.
        """

        print(
            """
            Flow complete.

            """
        )


if __name__ == "__main__":
    LlmEvalRemoteFlow()
