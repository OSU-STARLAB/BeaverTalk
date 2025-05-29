from comet import download_model, load_from_checkpoint
from datasets import load_dataset
from huggingface_hub import login

access_token = ""
login(access_token)

model_path = download_model("Unbabel/wmt22-cometkiwi-da")
model = load_from_checkpoint(model_path)

src = 'en'
tgt = 'zh'

dataset = load_dataset('agostinvic/opensubtitles.2018.paired.en-zh', split='train')
#dataset = dataset.shuffle(seed=42)  # Shuffle the dataset for randomness
#dataset = dataset.select(range(3000000))  # Select a subset of 1000 examples for testing

# Filter the dataset using length
print("Dataset size before filtering:", len(dataset))

dataset = dataset.filter(lambda ex: len(ex[src]) >= 25 and len(ex["mem_bank"]) >= 25)

dataset = dataset.map(
    lambda ex:{
        **ex, 
        src: ex[src].replace("- ", ""),
        tgt: ex[tgt].replace("- ", ""),
        'mem_bank': ex['mem_bank'].replace("- ", ""),
        }
    )

print("Filtered dataset size after length filter:", len(dataset))

# Filter the dataset using ...
dataset = dataset.filter(lambda ex: '...' not in ex[src] and '...' not in ex[tgt] and '...' not in ex["mem_bank"])
print("Filtered dataset size after ... filter:", len(dataset))

# Filter the dataset using [] or ()
dataset = dataset.filter(lambda ex: '[' not in ex[src] and ']' not in ex[src] and '(' not in ex[src] and ')' not in ex[src] 
                         and '[' not in ex[tgt] and ']' not in ex[tgt] and '(' not in ex[tgt] and ')' not in ex[tgt]
                         and '[' not in ex["mem_bank"] and ']' not in ex["mem_bank"] and '(' not in ex["mem_bank"] and ')' not in ex["mem_bank"]) 
print("Filtered dataset size after [] or () filter:", len(dataset))

# Filter the dataset using uppercase strings
dataset = dataset.filter(lambda ex: not ex[src].isupper() and not ex[tgt].isupper() and not ex["mem_bank"].isupper())

print("Filtered dataset size after uppercase filter:", len(dataset))

filter_chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
def english_char_in_line(line: str):
    char_in_line = any(char in filter_chars for char in line)
    return not char_in_line

dataset = dataset.filter(lambda ex: english_char_in_line(ex[tgt]))

print("Filtered dataset size after char:", len(dataset))

# Filter the dataset using COMET scores
def add_comet_score(batch):
    # Build the input for COMET model: list of dicts with "src" and "mt" keys.
    data = []
    # 'translation' is a list (one per example in the batch) of dictionaries.
    for src_i, tgt_i in zip(batch[src], batch[tgt]):
        # Assuming src is the source language and tgt is the machine translation.
        data.append({"src": src_i, "mt": tgt_i})
        # Score the batch (adjust batch_size and gpus as needed)
        # The output from model.predict should be a list with one score per input.
    scores = model.predict(data, batch_size=512, gpus=1)
    # It is assumed that model.predict returns a list of numbers.
    # (If the output is a list of dicts, for example [{"score": 0.8}, …] then you may need:
    #   scores = [s["score"] for s in scores]
    # Adjust accordingly based on your model version.)
    return {"comet_score": scores['scores']}


ds_with_scores = dataset.map(add_comet_score, batched=True, batch_size=512)

SCORE_THRESHOLD = 0.6
print("Filtering dataset using threshold =", SCORE_THRESHOLD)
filtered_ds = ds_with_scores.filter(lambda ex: ex["comet_score"] >= SCORE_THRESHOLD)

print("Filtered dataset size:", len(filtered_ds))

filtered_ds = filtered_ds.remove_columns(["comet_score"])

repo_id = "raffelm/opus-en-zh-filtered-mem-big3"
filtered_ds.push_to_hub(
repo_id,
commit_message="Add filtered dataset with COMET scores",
private=True,
)

print(f"Dataset pushed to {repo_id} on Hugging Face Hub.")  