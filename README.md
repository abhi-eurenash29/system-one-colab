# A System One model, trained on one Colab T4

This model doesn't write text. You give it a situation and a list of options, and it scores how well each option fits. This repo has Colab notebooks to train a small version and try it out.

It is a Colab port of **[VizuaraAI/system-one-from-scratch](https://github.com/VizuaraAI/system-one-from-scratch)** by Dr. Raj Dandekar and Vizuara AI Labs, which rebuilds **[CLM-8B](https://github.com/Contrastive-LM/CLM)**, the original model from Stanford and NVIDIA Research. See [Credits](#credits).

![How the model works, and its results](assets/results.png)

## How it works

```text
Question    -> Qwen3-8B (frozen) -> State head  -> 512 numbers --+
                                                                 +-> closest option wins
Each option -> Qwen3-8B (frozen) -> Action head -> 512 numbers --+
```

Only the two heads are trained, about 18.9 million parameters. Training uses vectors that the CLM authors computed in advance, so Qwen3-8B itself is needed only for the demo.

1. **Pre-training:** match each question to its answer among 8,192 answers in the batch.
2. **Mid-training:** add up to 10 *hard negatives* per question, which are wrong answers that look right.

## Results

All four rows use the same held-out questions and the same code.

| Model | Tricky Q&A (up to 10 similar wrong answers) | General Q&A (1 of 1,024) |
|---|---|---|
| This repo, pre-trained | 42.0% | 75.7% |
| **This repo, mid-trained** | **60.5%** | **75.2%** |
| CLM authors, pre-trained | 51.7% | 83.5% |
| CLM authors, mid-trained | 69.2% | 83.6% |

The tricky test has 191,161 questions. My run used 4 million question-answer pairs; the full dataset has about 62 million. The training log is in [`results/`](results/).

## Run it

1. **Train:** open `notebooks/1_train.ipynb` in [Google Colab](https://colab.research.google.com) (File > Open notebook > GitHub), choose a T4 GPU and run all. Start with `PRESET = "smoke"`, then switch to `"standard"`, which needs about 92 GB of disk. The last cell downloads your model.
2. **Try it:** open `notebooks/2_demo.ipynb`, run all and upload the zip from step 1. It works without a GPU, only more slowly.

`clm_colab.py` is the trainer on its own. The training notebook contains the same code.

## What I changed

- Runs on a single Colab GPU instead of Modal, using part of the data and resumable checkpoints.
- **The first layer starts centred on the data, and the learning rate warms up over 100 steps.** Without these, my first test run stayed at a loss of 9.01, which is ln(8,192), the score for random guessing. I applied both together, so I can't say how much each one helped.
- Leaves out the repo's agent post-training stage.

## Limitations

- **It fails outside its training style.** On 8 sample emails to route between 4 teams, it got 2 right, the same as guessing, and was often over 90% confident while wrong.
- **The percentages only compare the options given.** If every option is wrong, one still scores highest.
- **It can favour matching words over correct reasoning.** Asked why we see lightning before thunder, it gave 95% to a wrong option.

This is a learning project. Don't use it for real decisions.

## Credits

- **[system-one-from-scratch](https://github.com/VizuaraAI/system-one-from-scratch)**, by Dr. Raj Dandekar and the team at Vizuara AI Labs. The training recipe and the code this port is based on.
- **[CLM](https://github.com/Contrastive-LM/CLM)**, by Jacky Kwok, Hangoo Kang, Tarun Suresh, Jon Saad-Falcon, Marco Pavone, Christopher Ré and Azalia Mirhoseini. The original model, the public vectors and the heads I compare against.
- **[Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B)**, by the Qwen team.
- The Colab port was written with help from Claude, by Anthropic.

I am not affiliated with any of these teams. If you use this work, please cite the CLM authors:

```bibtex
@misc{kwok2026contrastivelanguagemodels,
  title={Contrastive Language Models},
  author={Jacky Kwok and Hangoo Kang and Tarun Suresh and Jon Saad-Falcon and Marco Pavone and Christopher Ré and Azalia Mirhoseini},
  year={2026},
  note={Notion Blog},
  url={https://contrastive-lm.notion.site}
}
```

## Licence

The code is under the [Apache 2.0 licence](LICENSE), like the project it is based on. No data or model weights are included. According to the Vizuara repo, the Nemotron-derived training data is under the NVIDIA Open Data License.
