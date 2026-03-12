# AutoAdapt

This is the official implementation of AutoAdapt: An Automated Domain Adaptation Framework for Large Language Models

## Introduction
Large language models (LLMs) excel in open domains but struggle in specialized settings with limited data and evolving knowledge. Existing domain adaptation practices rely heavily on manual trial-and-error processes, incur significant hyperparameter complexity, and are highly sensitive to data and user preferences, all under the high cost of LLM training. Moreover, the interactions and transferability of hyperparameter choices across domains remain poorly understood, making adaptation gains uncertain even with substantial effort. To solve these challenges, we present AutoAdapt, a novel end-to-end automated framework for efficient and reliable LLM domain adaptation. AutoAdapt leverages curated knowledge bases from literature and open-source resources to reduce expert intervention. To narrow the search space, we design a novel multi-agent debating system in which proposal and critic agents iteratively interact to align user intent and incorporate data signals and best practices into the planning process. To optimize hyperparameters under tight budgets, we propose AutoRefine, a novel LLM-based surrogate that replaces costly black-box search. Across 10 tasks, AutoAdapt achieves a 25% average accuracy improvement over state-of-the-art Automated Machine Learning baselines with minimal optimization overhead.


## Installation and Quick Start

We recommend using a conda environment:

```bash
conda create --name autoadapt python=3.12.3
```

To install AutoAdapt, execute the following command, after cloning the repository:

```bash
pip install .
```

## Usage

AutoAdapt supports **two ways of usage**:
1. A **Command Line Interface (CLI)** 
2. A **React-based UI** that runs locally in your browser

Choose the option that best fits your needs.

### Option 1: Use AutoAdapt via CLI

Follow the steps below to configure and run AutoAdapt:

1. Navigate to the `app/sample` directory and create a `data` subdirectory. Place your training dataset, test dataset, and RAG context files (if needed) within this folder.

2. Update the configuration file located at `app/sample/conf/config.yaml` with the following:
   - Path to the project directory
   - Paths to the respective datasets and context documents
   - Column nomenclature specifications
   - Other optional configurations


3. Set the Hugging Face access token, OpenAI API Key and Serp API Key:

   ```bash
   export HF_ACCESS_TOKEN="your_hf_token"
   export API_KEY="your_openai_key"
   export SERPAPI_KEY="your_serpapi_key"
   ```

3. Customize the configuration file according to your requirements.

4. (Optional) Update the `app/sample/conf/user_preferences.md` file to specify any user preferences.

5. (Optional) Update/Add an evaluation function specific to your task in the `src/autoadapt/utils/template.py` file and specify the function name using the `evaluation.eval_func` config.

6. Navigate to the application directory (`app/sample`) and execute the following command to start AutoAdapt:

   ```bash
   python3 run.py
   ```

### Option 2: Use AutoAdapt via the UI 

Follow the steps below to configure and run AutoAdapt UI:

1. Ensure that [Node.js](https://nodejs.org/en/download) and [npm](https://docs.npmjs.com/downloading-and-installing-node-js-and-npm) is installed.

2. Set the Hugging Face access token, OpenAI API Key and Serp API Key:

   ```bash
   export HF_ACCESS_TOKEN="your_hf_token"
   export API_KEY="your_openai_key"
   export SERPAPI_KEY="your_serpapi_key"
   ```

3. Navigate to `app/react` and run the `setup.sh` file:
   ```bash
   cd app/react
   bash setup.sh
   ```

4. Once the servers have started, run the following command:
   ```bash
   bash start.sh
   ```

5. Open browser and navigate to http://localhost:8080.

Note: The templates provided in `src/autoadapt/template` can also be directly used by navigating to the required directory (e.g. `src/autoadapt/template/sft`) and changing the config file (e.g. `src/autoadapt/template/sft/conf/config.yaml`) within the directory, for domain-adaptation of LLM on hyperparameters chosen by the user.

## Intended Use

This repository provides research-oriented code and reference implementations for studying automated domain adaptation and agent‑based optimization techniques in machine learning systems. The primary goal of this project is to support experimentation, benchmarking, and academic or industrial research into model adaptation workflows, planning strategies, and evaluation methodologies.

The code in this repository is not a production‑ready system and is not intended to be deployed as a live service, integrated into operational decision‑making pipelines, or used to directly make or automate real‑world decisions affecting users, customers, or systems. It does not include hosted services, pretrained proprietary models, or runtime components that operate on live customer or production data.

This project does not provide end‑user AI applications, decision engines, or autonomous systems. Any outputs generated by experiments using this code are intended solely for offline analysis, research validation, and prototyping. Users are responsible for performing their own validation, safety assessments, and compliance reviews before applying concepts or code from this repository in downstream systems or production environments.

## Contributing

This project welcomes contributions and suggestions.  Most contributions require you to agree to a
Contributor License Agreement (CLA) declaring that you have the right to, and actually do, grant us
the rights to use your contribution. For details, visit [Contributor License Agreements](https://cla.opensource.microsoft.com).

When you submit a pull request, a CLA bot will automatically determine whether you need to provide
a CLA and decorate the PR appropriately (e.g., status check, comment). Simply follow the instructions
provided by the bot. You will only need to do this once across all repos using our CLA.

This project has adopted the [Microsoft Open Source Code of Conduct](https://opensource.microsoft.com/codeofconduct/).
For more information see the [Code of Conduct FAQ](https://opensource.microsoft.com/codeofconduct/faq/) or
contact [opencode@microsoft.com](mailto:opencode@microsoft.com) with any additional questions or comments.

## Trademarks

This project may contain trademarks or logos for projects, products, or services. Authorized use of Microsoft
trademarks or logos is subject to and must follow
[Microsoft's Trademark & Brand Guidelines](https://www.microsoft.com/legal/intellectualproperty/trademarks/usage/general).
Use of Microsoft trademarks or logos in modified versions of this project must not cause confusion or imply Microsoft sponsorship.
Any use of third-party trademarks or logos are subject to those third-party's policies.
