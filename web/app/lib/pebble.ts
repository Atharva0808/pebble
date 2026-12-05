/**
 * Single source of truth for all model / training facts shown on the site.
 * Update TRAINING as your Colab run progresses — every page reads from here.
 */

export const GITHUB_URL = "https://github.com/Atharva0808/pebble";

export const MODEL = {
  params: "24M",
  layers: 12,
  dModel: 512,
  heads: 16,
  stateSize: 64,
  vocab: 8192,
  context: 512,
};

export const TRAINING = {
  status: "In progress" as "In progress" | "Complete",
  step: 2460,
  totalSteps: 20000,
  bestValLoss: 1.75,
  dataset: "TinyStories",
  datasetDetail: "2.1M stories · 469M tokens",
  hardware: "1× NVIDIA L4 (Google Colab)",
  precision: "bfloat16",
  optimizer: "AdamW · warmup + cosine",
};

/** A real, unedited sample printed by train.py during training. */
export const SAMPLE = {
  step: 1000,
  prompt: "Once upon a time, a little dog",
  completion:
    " named Max was very hungry. He lived in a big house with his family. One day, Max saw a big hole in the ground. He wanted to find something nice to eat.",
};

export const STORY_STARTERS = [
  "Once upon a time, a little dog",
  "Lily found a shiny red ball",
  "The small cat was scared of the rain",
  "Tom and his mom went to the park",
];
