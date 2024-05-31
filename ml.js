import fs from "fs/promises";
import * as tfjs from "@tensorflow/tfjs-node";

const model = await tfjs.node.loadSavedModel("./models/opennsfw2");

async function classify(file) {
  const predictions = tfjs.tidy(() => {
    const tensor = tfjs.node
      .decodeImage(file)
      .resizeBilinear([224, 224])
      .div(255)
      .expandDims(0);
    const output = model.predict(tensor).unstack()[0];
    return output;
  });
  const output = predictions.data();
  tfjs.dispose(predictions);
  return output;
}

let nsfwFiles = await fs.readdir("./nsfw");
for (const path of nsfwFiles) {
  let file = await fs.readFile("./nsfw/" + path);
  let nsfwChance = await classify(file);
  console.log(`${path}    |   ${nsfwChance}`);
}
