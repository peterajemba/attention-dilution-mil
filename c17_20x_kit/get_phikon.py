"""Downloads Phikon (owkin/phikon) at a fixed revision from Hugging Face into ./phikon and checks
the weights' SHA-256. Phikon is Owkin's model under Owkin's non-commercial licence; read it at
https://huggingface.co/owkin/phikon before running. It is not shipped in this kit."""
import os, sys, hashlib, requests
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "phikon")
REV = "057cc0295895c2df3dd7681a89680da6015cbefe"
SHA = {"model.safetensors": "d01642bfeb683c6b039622eca273e0a8e4208065a4595b63edba178c1c4cfa68",
       "config.json": "5348a14c94389d2eaed3c3a06727500e038a7723bc6d368acd03abd4bd2ce9eb"}
os.makedirs(OUT, exist_ok=True)
for f in ("config.json", "preprocessor_config.json", "README.md", "model.safetensors"):
    dst = os.path.join(OUT, f)
    if not os.path.exists(dst):
        print("downloading", f, flush=True)
        with requests.get(f"https://huggingface.co/owkin/phikon/resolve/{REV}/{f}", stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(dst + ".part", "wb") as fh:
                for ch in r.iter_content(1 << 20): fh.write(ch)
        os.replace(dst + ".part", dst)
    if f in SHA:
        h = hashlib.sha256(open(dst, "rb").read()).hexdigest()
        if h != SHA[f]: sys.exit(f"{f}: checksum mismatch ({h}); delete the phikon folder and try again")
print("Phikon ready, revision", REV[:7], "checksums match")
