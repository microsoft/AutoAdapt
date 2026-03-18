import numpy as np
import torch
from .methods_utils import cossim_np, submodular_function, submodular_optimizer

import sentence_transformers
import math
import tqdm 

class DynamicArgs:
    def __init__(self):
        pass

    def __setattr__(self, name, value):
        self.__dict__[name] = value

class SubmodularEmb():
    def __init__(self, dataset, cfg, model_name='intfloat/e5-large-v2', fraction=0.5, random_seed=None, specific_model=None,
                 function="LogDeterminant", greedy="ApproximateLazyGreedy", metric="cossim", **kwargs):

        if greedy not in submodular_optimizer.optimizer_choices:
            raise ModuleNotFoundError("Greedy optimizer not found.")
        self._greedy = greedy
        self._metric = metric
        self._function = function

        SentenceTransformer = sentence_transformers.SentenceTransformer
        if torch.cuda.is_available():
            self.emb_model = SentenceTransformer(model_name, device='cuda')
        else:
            self.emb_model = SentenceTransformer(model_name, device='cpu')

        self.cfg = cfg
        self.dataset = dataset
        self.dataset_indices = np.arange(len(dataset))
        self.coreset_size = round(len(dataset)*fraction)

        self.args = DynamicArgs()
        self.args.print_freq = 1

    def generate_model_embeddings(self, input):
        input_texts = [f"query : {i}" for i in input]
        embeddings = self.emb_model.encode(input_texts, normalize_embeddings=True)
        return embeddings

    def calc_embeddings(self, batch_size=64):

        input_text = self.dataset[self.cfg.data.input_column]
        response_text = self.dataset[self.cfg.data.response_column]

        text_data_list = []
        for idx in range(len(input_text)):
            text = input_text[idx] + ' \n ' + response_text[idx]
            text_data_list.append(text)

        num_data_samples = len(text_data_list)
        num_batches = math.ceil(num_data_samples / batch_size)
        embeddings = []
        for batch in tqdm.tqdm(range(num_batches)):
            start_idx = batch*batch_size
            end_idx = min((batch+1)*batch_size, num_data_samples)
            batch_data = text_data_list[start_idx:end_idx]
            batch_embeddings = self.generate_model_embeddings(batch_data)
            embeddings.append(batch_embeddings)
        embeddings = np.concatenate(embeddings, axis=0)
        return embeddings

    def run(self):

        # Turn on the embedding recorder and the no_grad flag
        with torch.no_grad():

            # Calculate embeddings into a matrix
            embeddings = self.calc_embeddings()
            # Instantiate a submodular function
            submod_function = submodular_function.__dict__[self._function](index=self.dataset_indices,
                                        similarity_kernel=lambda a, b: cossim_np(embeddings[a], embeddings[b]))
            submod_optimizer = submodular_optimizer.__dict__[self._greedy](args=self.args, index=self.dataset_indices,
                                                                                budget=self.coreset_size)
            selection_result = submod_optimizer.select(gain_function=submod_function.calc_gain,
                                                        update_state=submod_function.update_state)

        return {"indices": selection_result}

    def select(self, **kwargs):
        selection_result = self.run()
        return selection_result


