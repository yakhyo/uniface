# Stores

FAISS-backed vector store for fast similarity search over embeddings.

::: info Optional dependency
```bash
pip install faiss-cpu
```
:::

---

## How It Works

<figure>
  <img src="@figures/vector_store.jpg" alt="Faces are turned into embeddings and added to the store, then a new face is compared with every row">
  <figcaption>Real ArcFace embeddings and scores. Each colored strip is the 512 numbers of one face.</figcaption>
</figure>

The store lives in your program's memory. It keeps embeddings and metadata, not photos.

**Index**

1. Detect the face, align it and turn it into an embedding.
2. `add()` puts the embedding in the FAISS index and your metadata in a list, at the same row number.
3. `save()` writes both to `db_path`, and `load()` reads them back.

**Search**

1. Make an embedding of the new face with the same recognizer.
2. `search()` compares it with every row and takes the best score.
3. Above the threshold, it returns the metadata of that row and the score. Otherwise it returns `None` and the score.

---

## FAISS

```python
from uniface.stores import FAISS
```

UniFace uses a [FAISS `IndexFlatIP` index](https://github.com/yakhyo/uniface/tree/main/uniface/stores)
to compare vectors by inner product. For cosine similarity, normalize both the stored vectors and the query
to unit length. Call `get_normalized_embedding` with the same recognizer for both.
The store does not normalize inputs.

Each vector is paired with a metadata `dict` that can carry any
JSON-serialisable payload (person ID, name, source path, etc.).

### Constructor

```python
store = FAISS(embedding_size=512, db_path="./vector_index")
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `embedding_size` | `int` | `512` | Dimension of embedding vectors |
| `db_path` | `str` | `"./vector_index"` | Directory for persisting index and metadata |

---

### Methods

#### `add(embedding, metadata)`

Add a single embedding with associated metadata.

```python
store.add(embedding, {"person_id": "alice", "source": "photo.jpg"})
```

| Parameter | Type | Description |
|-----------|------|-------------|
| `embedding` | `np.ndarray` | L2-normalized embedding vector |
| `metadata` | `dict[str, Any]` | Arbitrary JSON-serialisable key-value pairs |

---

#### `search(embedding, threshold=0.4)`

Find the closest match for a query embedding.

```python
result, similarity = store.search(query_embedding, threshold=0.4)
if result is not None:
    print(result["person_id"], similarity)
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `embedding` | `np.ndarray` | — | L2-normalized query vector |
| `threshold` | `float` | `0.4` | The best cosine similarity must be strictly greater than this value |

**Returns:** `(metadata, similarity)` if a match is found, or `(None, similarity)` when the best score is at or below the threshold. An empty index returns `(None, 0.0)`.

---

#### `remove(key, value)`

Remove all entries where `metadata[key] == value` and remove the corresponding vectors from the index.

```python
removed = store.remove("person_id", "bob")
print(f"Removed {removed} entries")
```

| Parameter | Type | Description |
|-----------|------|-------------|
| `key` | `str` | Metadata key to match |
| `value` | `Any` | Value to match |

**Returns:** Number of entries removed.

---

#### `save()`

Persist the FAISS index and metadata to disk.

```python
store.save()
```

Writes two files to `db_path`:

- `faiss_index.bin` — binary FAISS index
- `metadata.json` — JSON array of metadata dicts

---

#### `load()`

Load a previously saved index and metadata.

```python
store = FAISS(db_path="./vector_index")
loaded = store.load()  # False if either file is missing
```

**Returns:** `True` if loaded successfully, `False` if files are missing.

**Raises:** `RuntimeError` if the files cannot be read, the embedding dimension differs or the number of metadata entries differs from the index size.

---

### Properties

| Property | Type | Description |
|----------|------|-------------|
| `size` | `int` | Number of vectors in the index |
| `len(store)` | `int` | Same as `size` |

---

## Example: End-to-End

Provide `alice.jpg` and `unknown.jpg` in the working directory. Each call uses the largest detected face.
The example saves an index in `my_index/`. Choose an unused directory to avoid replacing an existing index.

```python
import cv2
from uniface.detection import RetinaFace
from uniface.recognition import ArcFace
from uniface.stores import FAISS

detector = RetinaFace()
recognizer = ArcFace()

# Build
store = FAISS(db_path="./my_index")

image = cv2.imread("alice.jpg")
if image is None:
    raise FileNotFoundError("alice.jpg")
faces = detector.detect(image, max_num=1)  # largest face only
if not faces:
    raise ValueError("No face detected in the image.")
embedding = recognizer.get_normalized_embedding(image, faces[0].landmarks)
store.add(embedding, {"person_id": "alice"})
store.save()

# Search
store2 = FAISS(db_path="./my_index")
if not store2.load():
    raise FileNotFoundError("No saved index in ./my_index")

query = cv2.imread("unknown.jpg")
if query is None:
    raise FileNotFoundError("unknown.jpg")
faces = detector.detect(query, max_num=1)  # largest face only
if not faces:
    raise ValueError("No face detected in the query.")
emb = recognizer.get_normalized_embedding(query, faces[0].landmarks)

result, sim = store2.search(emb)
if result is not None:
    print(f"Matched: {result['person_id']} (similarity: {sim:.3f})")
else:
    print(f"No match (similarity: {sim:.3f})")
```

---

## See Also

- [Face Search Recipe](../recipes/face-search.md) - Building and querying indexes
- [Recognition Module](recognition.md) - Embedding extraction
- [Thresholds Guide](../concepts/thresholds-calibration.md) - Tuning similarity thresholds
- [CLI Tools](https://github.com/yakhyo/uniface/blob/main/tools/README.md) - Command-line scripts for all UniFace modules
