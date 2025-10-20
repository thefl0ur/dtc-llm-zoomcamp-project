## Your (worst) personal cooking adviser

### Data Talks Club [LLM Zoomcamp](https://github.com/DataTalksClub/llm-zoomcamp) Project

Cooking is an art. But to create art you need refecences. With this RAG-system, you can utilize power on **L**arge**L**anguage**M**odels with curated (by [Food.com](Food.com)) reciepies database.

System provide consersational AI-helper to choose recipe and guide you through process of cooking.

## Asknoledge 

This project is built around the capabilities of a local LLMs.  
Running the model locally provides full control and data privacy, but it also means performance and accuracy depend heavily on your local hardware and the specific model used.

## Running

### Preparing

1. Getting dataset.  
Data set available on [Kaggle](https://www.kaggle.com/datasets/irkaal/foodcom-recipes-and-reviews). Ingestion script expects `.parquet` file.  

2. Obtaining model.  
For running model on edge is used [llama.cpp](https://github.com/ggml-org/llama.cpp/) (Huge shoutout for its author and contributors) as inference.  
You can use almost any model you can find on [HuggingFace.co](https://huggingface.co/models?pipeline_tag=text-generation&library=gguf&sort=trending) while it is in `.GGUF` format.  
I was using [`GEMMA-3-1B-IT`](https://huggingface.co/unsloth/gemma-3-1b-it-GGUF) model.
Place model inside `models` folder or adjust `docker-compose.yml`

3. Init python environment.  
Project uses `uv` with all requirements described in `pyproject.toml`.  
Run `uv sync` so sync env and install packages.

4. Project settings.  
Settings for app and docker-compose located in `.env` file

```
MODEL_NAME=gemma-3-1b-it-Q3_K_M.gguf       # file with model located in models folder
MODEL_NAME_ALT=                            # file with alt model located in models folder
                                           # can be used for additional LLM evaluation

OPENAI_API_BASE=http://localhost:8080/v1   # local running llm, to use openAI leave empty
OPENAI_API_KEY=none                        # unused (default) for local model
OPENAI_MODEL=local-llama                   # name of model to use

QANDRANT_URL=http://localhost:6333         # address of running qdrant db
COLLECTION_NAME=recipes                    # name of collection used by vector db

MONGO_DB=mongodb://localhost:27017/rag     # address of running MongoDB
```

Before next step you have to run dependencies - local LLM, Qdrant and Mongo DBs.
For MongoDB on start up will be create base and collection. Qdrant will be empty until you ingest data into it.


### Ingestion

To run ingestion execute script `ingestion.py`.
It will connect to QANDRANT_URL and insert data from provided file into COLLECTION_NAME

```bash
usage: ingestion.py [-h] [-c COUNT] file
```

Example:
Inserting 10 records from file `sample.parquet`
```bash
PYTHONPATH=. uv run scripts/ingestion.py /home/thefl0ur/sample.parquet -c 10
```

### Evaluation

To run Evaluation execute script `evaluation.py`. Results will be printed to stdout.

By default, LLM evaluation use only primary model. By changing `USE_ALT_LLM_JUDGE` to `True` in evaluation script
you can use another model to evaluate RAG flow.

To run second local model provided `docker-compose.llm_alt.yml`. It will execute model `MODEL_NAME_ALT` and create endpoint on `http://localhost:8090/v1`. As this alternative model is not using by default, there is no settings in `env` file for it, except `MODEL_NAME_ALT` used by docker-compose service.

You can modify settings of this alternative client by providing settings to `client_llm_alt` object manually.

To start container with alternative model execute:

```bash
docker compose -f docker-compose.llm_alt.yml up -d
```

To run evaluation script:

```bash
PYTHONPATH=. uv run scripts/evaluation.py
```

### Core app

After all prepping steps, fire next command to start `Streamlit` UI, allowing to communicate with system.

```bash
uv run streamlit run rag_app/app.py
```

I understand how complicated this all is and for lazy ones in `misc/` folder there is a small preview of application.

[▶ Watch demo](misc/streamlit-app.webm)


### Monitoring

No proper monitoring included, but user can give thumbs up/down to generated response - this data is saved into MongoDB.

 Schema for saved feedback response
 
 ```
 {
  query: str
  response: str
  positive: 0 | 1
  context: list[dict]
  created_at: datetime(utc)
 }
 ```


## Evaluation metrics

After this step I was ready to give up. While Idea of local llm is cools, without access to _good_ hardware this is absolute disaster.
In my case it was running on next setup:

```
System:
  Kernel: 6.8.0-84-generic arch: x86_64 bits: 64 compiler: gcc v: 13.3.0
  Desktop: Xfce v: 4.18.1 Distro: Xubuntu 24.04.3 LTS (Noble Numbat)
CPU:
  Info: dual core model: Intel Core i5-3317U bits: 64 type: MT MCP
Graphics:
  Device-1: Intel 3rd Gen Core processor Graphics vendor: ASUSTeK driver: i915
Info:
  Memory: total: 8 GiB note: est. available: 9.42 GiB used: 4.97 GiB (52.7%)
```

I previously play with local models, but never try to use them seriously.

### Retrieval

Simple hit metrics was used - searching in vector DB using cosine similarity.
Corpus of questions was generated by model.

**Hit Rate**: 0.65

**MRR**: 0.53

As we can see, it is barely better then random.
Each request to model takes about 1 minute, and not even guarantees that LLM return expected result - after some playing, dataset was reduced to 50 entries, end even so, it takes almost 1 hour to generate questions, and successfully was generated questions for less then 60% (258/500).

Other problem, that such small model is pretty dumb - many questions not even close to what user probably want or just ignores guidelines.

Because of that, I don't event try to implement what I was planning originally -  preprocess user request, extract keywords to use them as filters and limitation before song cousine similarity search in vectorDB.


### LLM

**LLM-as-judge**

And here things was even worse, but I already was not surprised. It takes more than 6 hours (_funny fact: usually I sleep less than that_) to process 258 questions and get 213 confessions from LLM that it cant provide answer.

Because of unbelievable performance, I decide to not use other model (originally planned to use `Qwen3-1.7B-Q4_K_S` - a thinking model, but oblivions it is even slower on my hardware).

Any way, results are next:

**Not including results where LLM can't answer using context**

RELEVANT: 77.8% (35/45)

PARTLY_RELEVANT: 20% (9/45)

NON_RELEVANT: 2.2% (1/45)

**Full results**

Somehow model decide that answer `MAYBE` used as placeholder for cases what context does not contain answer is `PARTLY_RELEVANT`. Oh, sweet black box...

PARTLY_RELEVANT: 72.89 % (188/258)

RELEVANT: 14% (36/258)

NON_RELEVANT: 13.2% (34/258)

**Using alternative model**

As we know how slow process it, I never actually try to evaluate whole process with alternative model, rather just test that this flow works.

But considering fact, that `Qwen3` have slightly more params and reasoning function can expect even less numbers of `RELEVANT` and `PARTLY_RELEVANT` results.
