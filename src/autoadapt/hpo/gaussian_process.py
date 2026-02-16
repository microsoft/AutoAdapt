# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


import gpytorch
import torch
import scipy

# We use the simplest form of GP model, with Squared Exponential Kernel 
class ExactGPModel(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood):
        super(ExactGPModel, self).__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel())

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)

class GPWrapper():

    def __init__(self, train_x, train_y):
        # initialize likelihood and model
        self.likelihood = gpytorch.likelihoods.GaussianLikelihood()
        self.model = ExactGPModel(train_x, train_y, self.likelihood)
        self.train_x = train_x
        self.train_y = train_y

    def train(self):
        # Find optimal model hyperparameters
        self.model.train()
        self.likelihood.train()
        training_iter = 25

        # Use the adam optimizer
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.1)  # Includes GaussianLikelihood parameters

        # "Loss" for GPs - the marginal log likelihood
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(self.likelihood, self.model)

        print("Fitting Gaussian Process Model...")
        for i in range(training_iter):
            # Zero gradients from previous iteration
            optimizer.zero_grad()
            # Output from self.model
            output = self.model(self.train_x)
            # Calc loss and backprop gradients
            loss = -mll(output, self.train_y)
            loss.backward()
            print('Iter %d/%d - Loss: %.3f   lengthscale: %.3f   noise: %.3f' % (
                i + 1, training_iter, loss.item(),
                self.model.covar_module.base_kernel.lengthscale.item(),
                self.model.likelihood.noise.item()
            ))
            optimizer.step()
        print("Done!")

    def infer_preds(self, test_x):

        self.model.eval()
        self.likelihood.eval()

        f_preds = self.model(test_x)
        y_preds = self.likelihood(f_preds)

        return f_preds

    def acquisition_objective(self, test_x, var_scale=1.0, use_std=False):
        """
        Acquisition-style objective that returns mean + variance (or mean + std if use_std=True).

        Args:
            test_x (torch.Tensor): Input points to evaluate (shape: n x d).
            var_scale (float): Multiplier for the variance (default 1.0).
            use_std (bool): If True, use standard deviation (sqrt(variance)) instead of variance.

        Returns:
            torch.Tensor: mean + var_scale * (variance or std) with same shape as the predictive mean.
        """
        self.model.eval()
        self.likelihood.eval()

        with torch.no_grad():
            f_preds = self.model(test_x)
            y_preds = self.likelihood(f_preds)

            mean = y_preds.mean
            var = y_preds.variance

            if use_std:
                uncertainty = torch.sqrt(var)
            else:
                uncertainty = var

            # Ensure broadcasting works: both mean and uncertainty are tensors of same shape
            return mean + var_scale * uncertainty

    def infer_likelihood(self, test_x, y_guess):

        self.model.eval()
        self.likelihood.eval()

        f_preds = self.model(test_x)
        y_preds = self.likelihood(f_preds)
        # Compute likelihood of y_guess under model
        mean = y_preds.mean[0].item()
        variance = y_preds.variance[0].item()
        y_guess_likelihood = scipy.stats.norm(mean, variance).pdf(y_guess.item())

        return y_guess_likelihood



