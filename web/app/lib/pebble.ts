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
  step: 3580,
  totalSteps: 20000,
  bestValLoss: 1.64,
  dataset: "TinyStories",
  datasetDetail: "2.1M stories · 469M tokens",
  hardware: "1× NVIDIA L4 (Google Colab)",
  precision: "bfloat16",
  optimizer: "AdamW · warmup + cosine",
};

/** A real, unedited sample printed by train.py during training. */
export const SAMPLE = {
  step: 3500,
  prompt: "Once upon a time, a little dog",
  completion:
    " named Spot was very tired. He lived in a big house with his family. One day, he saw a big door that was locked. Spot wanted to see what was inside, so he went and opened the door. The monster said, \"I'm sorry little dog, I will never hurt you!\" Spot was scared, but he decided to trust the monster. They became good friends and played together every day.",
};

export const STORY_STARTERS = [
  "Once upon a time, a little dog",
  "Lily found a shiny red ball",
  "The small cat was scared of the rain",
  "Tom and his mom went to the park",
];
