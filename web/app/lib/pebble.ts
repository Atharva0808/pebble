/**
 * Single source of truth for all model / training facts shown on the site.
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
  status: "Complete" as "In progress" | "Complete",
  step: 20000,
  totalSteps: 20000,
  bestValLoss: 1.35,
  perplexity: 3.87,
  dataset: "TinyStories",
  datasetDetail: "2.1M stories · 469M tokens",
  hardware: "NVIDIA L4 / T4 (Google Colab)",
  precision: "bfloat16",
  optimizer: "AdamW · warmup + cosine",
};

/** Unedited output generated directly from the trained Step 20,000 checkpoint (`val_loss = 1.3537`). */
export const SAMPLE = {
  step: 20000,
  prompt: "Once upon a time, a little dog",
  completion:
    ' named Max went for a walk with his owner. They walked through the park, and Max saw a big bone on the ground. "Can I have that bone, please?" he asked his owner. His owner said, "No, Max. This bone is not available for us to buy. Let\'s find something else to play with." Max was sad, but then he saw a little girl who was crying because she had lost her ball. Max wanted to help her, so he ran after the girl and barked very loud. The little girl stopped and looked at Max. "You\'re so cute!" she said. Max felt proud of himself for helping someone in need. He wagged his tail and walked away, happy to have helped someone.',
};

export const STORY_STARTERS = [
  "Once upon a time, a little dog",
  "Lily found a shiny red ball",
  "The small cat was scared of the rain",
  "Tom and his mom went to the park",
  "One sunny morning, a curious little rabbit",
  "Deep in the green forest, a tiny bird",
  "Ben built a tall castle out of wooden blocks",
  "Mia opened the old wooden box and saw",
  "A friendly bear named Barnaby loved to bake",
  "Sam lost his favorite blue toy car in the garden",
  "Two best friends walked down to the quiet river",
  "On a windy afternoon, a bright yellow kite",
  "Lucy wanted to help her dad make breakfast, so she",
  "Under the big oak tree, a little squirrel hid",
  "Max heard a soft knocking sound at the bedroom door",
  "Every night before bed, the little owl looked at the stars",
];
