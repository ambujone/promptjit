# Put promptjit on Hugging Face

In five steps everybody can watch a tiny AI take over the work and see what they could be
losing, with no login and nothing to install. Run them in the promptjit folder on your Mac:

1. Get the `hf` command: `brew install hf`
2. Log in to the account `ambuj1` with the link that this prints: `hf auth login`
3. Create the Space: `hf repos create ambuj1/cut-your-ai-bill --type space --sdk static`
4. Upload the page: `hf upload ambuj1/cut-your-ai-bill spaces/demo . --type space`
5. Open it, press play and share it: `open https://huggingface.co/spaces/ambuj1/cut-your-ai-bill`

**See it first.** Run `python3 -m http.server -d spaces/demo` and open `http://localhost:8000`.

**Bring it up to date.** `python3 -m tests.make_space` takes the demo from
[the web page](https://ambujone.github.io/promptjit/#demo) again. Then run step 4 again.
