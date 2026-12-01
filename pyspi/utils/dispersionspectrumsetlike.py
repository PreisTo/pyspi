import logging
import math
import os
from functools import reduce

import numpy as np
from threeML.io.plotting.data_residual_plot import ResidualPlot
from threeML.plugins.DispersionSpectrumLike import DispersionSpectrumLike
from threeML.utils.spectrum.integration_functions import (
    riemann_integral_edges,
    riemann_integral_values,
    simpson_integral_edges,
    simpson_integral_values,
    trapz_integral_edges,
    trapz_integral_values,
)

from pyspi.utils.cluster_fit_core import extract_pointing_info
from pyspi.utils.livedets import get_live_dets_pointing
from pyspi.utils.single_group_utils import logLcore
from pyspi.utils.spi_disp import SPIPointingPlugin

log = logging.getLogger(__name__)


class DispersionSpectrumSetLike(DispersionSpectrumLike):
    """
    3ML plugin that holds multiple SPIPointingPlugins

    """

    def __init__(
        self,
        name,
        binned_spec_with_disp_dict,
        **kwargs,
    ):
        self._name = name
        self._binned_spec_with_disp_dict = binned_spec_with_disp_dict
        self._binned_spec_with_disp_list = []
        for d in self._binned_spec_with_disp_dict:  # detectors
            for v in self._binned_spec_with_disp_dict[d].values():  # pointings
                self._binned_spec_with_disp_list.append(v)

        rsps = []
        for b in self._binned_spec_with_disp_list:
            rsps.append(b.response)
        self._responses = rsps
        self._len_dets = len(self._binned_spec_with_disp_dict.keys())
        self._len_echans = len(self._responses[0].ebounds) - 1
        self._len_pointings = len(next(iter(self._binned_spec_with_disp_dict.values())))

        self._t_elapsed = np.empty(
            (
                self._len_dets,
                self._len_pointings,
            )
        )
        for i, d in enumerate(self._binned_spec_with_disp_dict.keys()):
            for j, p in enumerate(self._binned_spec_with_disp_dict[d].keys()):
                self._t_elapsed[i, j] = self._binned_spec_with_disp_dict[d][
                    p
                ].observed_spectrum.exposure
        self._counts = np.empty((self._len_dets, self._len_echans, self._len_pointings))
        temp_counts = np.empty((self._len_dets, self._len_pointings, self._len_echans))
        for i, d in enumerate(self._binned_spec_with_disp_dict.keys()):
            for j, p in enumerate(self._binned_spec_with_disp_dict[d].keys()):
                temp_counts[i, j] = self._binned_spec_with_disp_dict[d][
                    p
                ].observed_spectrum.counts

        self._counts = temp_counts.swapaxes(1, 2)

        self._monte_carlo_energies = self._responses[
            0
        ].monte_carlo_energies  # they have to be the same for all responses
        self._ebounds = self._responses[0].ebounds
        # they have to be the same for all responses

        # TODO: !!!
        self._nuisance_parameters = {}
        self._model_integrate_method = "trapz"  # that one works for sure
        self._source_name = None

        self._has_contiguous_energies: bool = np.all(
            [
                b.observed_spectrum.is_contiguous()
                for b in self._binned_spec_with_disp_list
            ]
        )
        self._tag = None
        self._stokes = None

        self._predefined_energies: np.ndarray = self._monte_carlo_energies

        self._lgammas = 0.0

        flat = self._counts.ravel()

        for i in range(flat.size):
            self._lgammas -= math.lgamma(flat[i] + 1.0)

        # set something not None here so we can use the full _construct_counts_arrays
        for b in self._binned_spec_with_disp_list:
            b._background_noise_model = "poisson"

        self._last_b_rate = np.empty(
            (self._len_dets, self._len_echans), dtype=np.float64
        )
        self._like_model = None

    def set_model(self, likelihoodmodel):
        self._like_model = likelihoodmodel
        for bs in self._binned_spec_with_disp_list:
            bs.set_model(likelihoodmodel)

    def set_model_integrate_method(self, method: str):
        if method not in ["simpson", "trapz", "riemann"]:
            raise RuntimeError(
                "Only simpson, trapz and riemann are valid intergate methods."
            )

        self._model_integrate_method = method
        log.info(f"{self._name} changing model integration method to {method}")

        # if like_model already set, upadte the integral function
        if self._like_model is not None:
            for b in self._binned_spec_with_disp_list:
                b.response.set_function(self._integral_flux)

    def display_rsp(self):
        figs = []
        for r in self.responses:
            figs.append(r.plot_matrix())
        return figs

    @property
    def responses(self):
        return self._responses

    def get_model(self, precalc_fluxes=None):
        if precalc_fluxes is None:
            # Do that over all the ssurces
            precalc_fluxes = self._integral_flux()

        models = np.empty((self._len_dets, self._len_pointings, self._len_echans))
        for i, d in enumerate(self._binned_spec_with_disp_dict.keys()):
            for j, p in enumerate(self._binned_spec_with_disp_dict[d].keys()):
                models[i, j] = self._binned_spec_with_disp_dict[d][p].get_model(
                    precalc_fluxes
                )
        models = models.swapaxes(1, 2)
        return models

    def get_log_like(self):
        source_rates = self.get_model()
        logl = logLcore(
            source_rates,
            self._t_elapsed,
            self._counts,
            self._lgammas,
            self._last_b_rate,
        )
        if not np.isfinite(logl):
            return -1e100

        return logl

    def get_number_of_data_points(self):
        return self._len_pointings * self._len_dets * self._len_echans

    def display_model(self, *args, **kwargs):
        residual_plot = ResidualPlot(**kwargs)

        x = self._ebounds[:-1] + np.diff(self._ebounds) / 2
        y = np.zeros_like(x)
        y_exp = np.zeros_like(x)

        y_label = "Observed rate\n(counts s$^{-1}$ keV$^{-1}$)"
        for i, d in enumerate(self._binned_spec_with_disp_dict.keys()):
            for j, p in enumerate(self._binned_spec_with_disp_dict[d].keys()):

                # get the current plugin
                cp = self._binned_spec_with_disp_dict[d][p]
                # set the background counts
                cp._background_counts = (
                    self._last_b_rate[i] * cp.observed_spectrum.exposure
                )

                rebinned_quantities = cp._construct_counts_arrays(min_rate=1e-99)
                weighted_data = (
                    rebinned_quantities["new_observed_rate"] - self._last_b_rate[i]
                ) / rebinned_quantities["new_chan_width"]
                y += weighted_data
                y_exp += (
                    rebinned_quantities["expected_model_rate"]
                    / rebinned_quantities["chan_width"]
                )

        residual_plot.add_data(
            x,
            y / self._len_pointings,
            residuals=(y - y_exp) / y_exp,
            yerr=np.sqrt(y) / self._len_pointings,
            xerr=np.diff(self._ebounds) / 2,
            label=self._name,
        )

        residual_plot.add_model(x, y_exp / self._len_pointings, label="Model")

        return residual_plot.finalize(
            xlabel="Energy\n(keV)",
            ylabel=y_label,
            xscale="log",
            yscale="log",
            show_legend=True,
        )

    @classmethod
    def from_pointing_list(
        cls, name, pointing_list, energy_bins, mc_energies, dets=None, pointing_pos=None
    ):

        # TODO: make sure the energy bins are the same for all the plugins

        dets = [get_live_dets_pointing(p, event_types="single") for p in pointing_list]

        common_dets = reduce(np.intersect1d, dets)
        bs_dict = {}
        for pointing in pointing_list:
            path = os.path.join(
                os.environ.get("PYSPI", None),
                "pointing_data",
                pointing,
            )

            time_start, time_elapsed, energy_bins, counts_f = extract_pointing_info(
                path, pointing, energy_bins=energy_bins
            )
            for i, d in enumerate(common_dets):
                if str(d) not in bs_dict:
                    bs_dict[str(d)] = {}
                bs_dict[str(d)][pointing] = SPIPointingPlugin.from_data(
                    time_start,
                    time_elapsed[i],
                    counts_f[i],
                    energy_bins,
                    mc_energies,
                    pointing_number=pointing,
                    det=d,
                    pointing_pos=pointing_pos,
                )
        return cls(name=name, binned_spec_with_disp_dict=bs_dict)

    def rebin_on_source(self, *args, **kwargs):
        raise NotImplementedError("This function is not yet implemented")

    def rebin_on_background(self, *args, **kwargs):
        raise NotImplementedError("This function is not yet implemented")

    def _differential_flux(self, energies, likelihood_model=None):
        # will have to temp fix this while not available in 3ML

        if likelihood_model is None:
            likelihood_model = self._like_model
        if self._source_name is None:
            if not hasattr(self, "_n_sources"):
                self._n_sources = likelihood_model.get_number_of_point_sources()
            if not hasattr(self, "_positions"):
                self._positions = np.empty((self._n_sources, 2), dtype=float)
                for b in self._binned_spec_with_disp_list:
                    b.positions = self._positions

            fluxes = np.empty((self._n_sources, len(energies)), dtype=float)

            for i in range(self._n_sources):
                fluxes[i] = likelihood_model.get_point_source_fluxes(
                    i, energies, tag=self._tag, stokes=self._stokes
                )
                self._positions[i] = np.array(
                    likelihood_model.get_point_source_position(i)
                )

            return fluxes

        else:
            if not hasattr(self, "_n_sources"):
                self._n_sources = 1

            fluxes = np.empty((1, len(energies)), dtype=float)
            if not hasattr(self, "_positions"):
                self._positions = np.empty((self._n_sources, 2), dtype=float)
                for b in self._binned_spec_with_disp_list:
                    b.positions = self._positions

            fluxes[0] = likelihood_model.sources[self._source_name](
                energies, tag=self._tag, stokes=self._stokes
            )
            self._positions[0] = np.array(likelihood_model.get_point_source_position(0))

            return fluxes

    def _integral_flux(self, *args, **kwargs):
        # will have to temp fix this while not available in 3ML
        # We will always have predefined energies here
        # TODO: check if all integration methods work

        if self._model_integrate_method not in ["simpson", "trapz", "riemann"]:
            log.error("Only simpson, trapz and riemann are valid integral_methods.")
            raise RuntimeError()

        if self._model_integrate_method == "simpson":
            if self._has_contiguous_energies:
                e_edges = np.array(self._predefined_energies)
                return simpson_integral_edges(
                    e_edges, diff_flux_method=self._differential_flux
                )

            else:
                return simpson_integral_values(
                    args[0], args[1], diff_flux_method=self._differential_flux
                )

        elif self._model_integrate_method == "trapz":
            if self._has_contiguous_energies:
                e_edges = np.array(self._predefined_energies)
                return trapz_integral_edges(
                    e_edges, diff_flux_method=self._differential_flux
                )

            else:
                return trapz_integral_values(
                    args[0], args[1], diff_flux_method=self._differential_flux
                )

        elif self._model_integrate_method == "riemann":

            if self._has_contiguous_energies:

                e_edges = np.array(self._predefined_energies)
                return riemann_integral_edges(
                    e_edges, diff_flux_method=self._differential_flux
                )

            else:
                return riemann_integral_values(
                    args[0], args[1], diff_flux_method=self._differential_flux
                )

    def assign_to_source(self, source_name):
        if self._like_model is not None:
            assert source_name in self._like_model.sources
        for b in self._binned_spec_with_disp_list:
            b.assign_to_source(source_name)

    @property
    def integral_flux(self):
        return self._integral_flux
