# ============================================================
# Makefile for Hierarchical Clustering with Confidence
# ============================================================
.PHONY: fig1_sim figure1 figure2 fig3_sim figure3 fig4_sim figure4 fig5_sim figure5 fig6_sim figure6 figure7 real_data_pvalues fig8_sim figure8 fig9_sim figure9


# Variables
PYTHON := python
PYTHONPATH := $(CURDIR)/src
SRC_DIR := src
RESULTS_DIR := results
SIM_DIR := simulations
RAW_DIR := $(RESULTS_DIR)/raw
FIG_DIR := $(RESULTS_DIR)/figures
FIG1_RAW := results/raw/fig1
FIG3_RAW := results/raw/fig3
FIG4_RAW := results/raw/fig4_es
FIG5_RAW := results/raw/fig5
FIG6_RAW := results/raw/penguins

# Figure 1: dendrograms and K-hat histogram
fig1_sim:
	@echo "Running simulations for Figure 1."
	for b in 0 1 2 3 4 5 6 7 8 9; do \
		BATCH_ID=$$b NUM_BATCHES=10 REPS_PER_BATCH=10 $(PYTHON) simulations/fig1_simulations.py; \
	done

figure1:
	cd plotting && PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m plot_fig1
	@echo "Complete. Figure 1 saved in $(FIG_DIR)"

# Figure 2: WCSS/TSS and ARI
figure2:
	@echo "Running simulations for Figure 2"
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m simulations.fig2_simulations
	@echo "Simulation complete. Results saved in $(RAW_DIR)"
	cd plotting && PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m plot_fig2
	@echo "Complete. Figure 2 saved in $(FIG_DIR)"

# Figure 3 & 9: Comparison of ECDF and Type I error across randomization levels
validity_sim_cluster:
	# slurm for reference
	@echo "Submitting simulations to cluster."
	sbatch scripts/run_typeI_r.sh
	sbatch scripts/run_validity_r.sh
	@echo "Submitted."

validity_sim:
	# Here we use num_trials = 20 num_repeats = 1 for demonstration
	# In experiments we used 2000 trials for ECDF, 200 trials and 100 repeats for Type I error
	# Please change the parameters below accordingly to reproduce the plot.
	@echo "Running simulations for Figure 3"
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m simulations.check_validity --K 2 --num_trials 20
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m simulations.check_validity --K 3 --num_trials 20
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m simulations.type1_error --K 2 --num_trials 20 --num_repeats 1
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m simulations.type1_error --K 3 --num_trials 20 --num_repeats 1
	@echo "Simulation completed."
figure3:
	cd plotting && PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m plot_fig3_9 --K 2
	@echo "Complete. Figure 3 saved in $(FIG_DIR)"

figure9:
	cd plotting && PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m plot_fig3_9 --K 3
	@echo "Complete. Figure 9 saved in $(FIG_DIR)"

# Figure 4 & 10: Power comparison
power_sim_cluster:
	# slurm for reference
	@echo "Submitting simulations to cluster."
	# exact recovery
	sbatch scripts/run_cond_power_b.sh
	sbatch scripts/run_cond_power_g.sh
	sbatch scripts/run_cond_power_r.sh
	sbatch scripts/run_cond_power_f.sh
	# approximate recovery
	sbatch scripts/run_cond_power_b_ari.sh
	sbatch scripts/run_cond_power_g_ari.sh
	sbatch scripts/run_cond_power_r_ari.sh
	sbatch scripts/run_cond_power_ari_f.sh
	@echo "Submitted."


TRIALS := 2
power_sim:
	# Here we use num_trials = 2 for demonstration
	# In experiments we used 2000 trials
	# Please change the parameters below accordingly to reproduce the plot.
	@echo "Running simulations for Figure 4."
	# exact recovery
	for K in 2 3; do \
		for L in single average complete; do \
		  	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m simulations.rand_cond_power --K $$K --num_trials $(TRIALS) --linkage $$L; \
			PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m simulations.gao_cond_power --linkage $$L --K $$K --num_trials $(TRIALS); \
			PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m simulations.barber_cond_power --linkage $$L --K $$K --num_trials $(TRIALS); \
			PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m simulations.fission_cond_power --linkage $$L --K $$K --num_trials $(TRIALS); \
		done; \
	done
	for K in 2 3; do \
		PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m simulations.rand_cond_power --K $$K --num_trials $(TRIALS) --linkage minimax; \
	done


	# approximate recovery
	for K in 2 3; do \
		for L in single average complete; do \
		  	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m simulations.rand_cond_power_ari --K $$K --num_trials $(TRIALS) --linkage $$L; \
			PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m simulations.gao_cond_power_ari --linkage $$L --K $$K --num_trials $(TRIALS); \
			PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m simulations.barber_cond_power_ari --linkage $$L --K $$K --num_trials $(TRIALS); \
			PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m simulations.fission_cond_power_ari --linkage $$L --K $$K --num_trials $(TRIALS); \
		done; \
	done
	for K in 2 3; do \
		PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m simulations.rand_cond_power_ari --K $$K --num_trials $(TRIALS) --linkage minimax; \
	done
	@echo "Simulation completed."



figure4:
	cd plotting && PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m plot_cond_power_exact_approx \
		--K 2 \
		--exact-dataset cond_power_es \
		--approximate-dataset cond_power_es_ari \
		--output-folder cond_power_exact_approx_fisestsd
	@echo "Complete. Figure 4 saved in $(FIG_DIR)/cond_power_exact_approx_fisestsd"

figure10:
	cd plotting && PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m plot_cond_power_exact_approx \
		--K 3 \
		--exact-dataset cond_power_es \
		--approximate-dataset cond_power_es_ari \
		--output-folder cond_power_exact_approx_fisestsd
	@echo "Complete. Figure 4 saved in $(FIG_DIR)/cond_power_exact_approx_fisestsd"


# Figure 5: Histogram of Khat with varying delta
fig5_sim_cluster:
	# slurm for reference
	@echo "Submitting simulations to cluster."
	sbatch scripts/run_chooseK_batch.sh
	@echo "Submitted."


DELTA_LIST := 4 8 12
N_REP := 5
fig5_sim:
	# Here we use num_reps = 5 and delta = 4,8,12 for demonstration
	# In experiments we used 100 trials and delta = 4,6,8,10,12,14
	# Please change the parameters below accordingly to reproduce the plot.
	@echo "Running simulations for Figure 5."
	@for d in $(DELTA_LIST); do \
		for t in $$(seq 0 $(shell expr $(N_REP) - 1)); do \
			echo "delta=$$d trial=$$t"; \
			PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m simulations.Khat_delta --delta $$d --trial $$t; \
		done; \
	done

figure5:
	cd plotting && PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m plot_fig5
	@echo "Complete. Figure 5 saved in $(FIG_DIR)"

# Figure 6: tau selection
fig6_sim_cluster:
	@echo "Submitting tau-selection simulations to cluster."
	sbatch scripts/run_select_tau_over_k_qq.sh
	@echo "Submitted."

# fig6 simulation local example
fig6_sim:
	@echo "Running a small local example for Figure 6."
	@for linkage in complete average single minimax; do \
		echo "Running $$linkage linkage..."; \
		PYTHONPATH=$(PYTHONPATH) $(PYTHON) simulations/select_tau_over_k_qq.py \
			--taus 0.025 0.05 0.1 0.25 0.5 1 5 \
			--k-min 2 \
			--k-max 5 \
			--weighting min \
			--B 3 \
			--qq-trials 5 \
			--n 60 \
			--p 2 \
			--sigma 1 \
			--K 2 \
			--linkage $$linkage \
			--seed 42 \
			--n-jobs 1 \
			--outdir results/raw/fig6_local/$${linkage}_n60_p2_K2_selectK2-5_min_B3_trials5_seed42; \
	done
	@echo "Complete. Local Figure 6 simulation data saved in results/raw/fig6_local."

figure6:
	cd plotting && PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m plot_tau_selection_over_k_qq \
		--results-dir ../results/raw/tau_selection_over_k_qq_min \
		--n 60 \
		--p 2 \
		--K 2 \
		--output ../results/figures/tau_selection_over_k_min_qq_n60_p2_K2.png
	@echo "Complete. Figure 6 saved in $(FIG_DIR)"

# Figure 7: Penguin Dataset
penguin_choose_tau:
	@echo "Submitting Penguin tau-selection simulations to cluster."
	@JOB_ID=$$(sbatch --parsable scripts/run_tau_over_k_penguin.sh); \
	echo "Submitted array job $$JOB_ID"; \
	sbatch --dependency=afterok:$$JOB_ID scripts/run_penguin_tau_over_k_min_summary.sh
	@echo "The summary job will run after all array jobs finish."


fig7_sim_cluster:
	# slurm for reference
	@echo "Submitting simulations to cluster."
	sbatch scripts/run_penguin_batch.sh
	@echo "Submitted."
	@echo "Running stability experiments..."
	cd simulations && PYTHONPATH=$(PYTHONPATH) $(PYTHON) stability.py
	@echo "Complete."

N_TRIALS := 1
fig7_sim:
	@echo "Running simulations for Figure 7..."
	@for t in $$(seq 0 $(shell expr $(N_TRIALS) - 1)); do \
		echo "Running trial $$t"; \
		PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m simulations.penguin_K_batch --trial_id $$t; \
	done
	@echo "Submitted."
	cd simulations && PYTHONPATH=$(PYTHONPATH) $(PYTHON) stability.py
	@echo "Complete."

figure7:
	cd plotting && PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m plot_fig7
	@echo "Complete. Figure 7 saved in $(FIG_DIR)"

real_data_pvalues:
	@echo "Computing p-values for the penguin data..."
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m simulations.penguin_compute_pvalues
	@echo "Complete. Results saved in $(RAW_DIR)/penguin_method_comparison.csv"

# Figure 8: WCSS/TSS and ARI across different deltas
figure8:
	@echo "Running simulations for Figure 8"
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m simulations.fig8_simulations
	@echo "Simulation complete. Results saved in $(RAW_DIR)"
	cd plotting && PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m plot_fig8
	@echo "Complete. Figure 8 saved in $(FIG_DIR)"

# Figure 11: ECDF with different linkages
fig11_sim_cluster:
	@echo "Submitting simulations to cluster."
	sbatch scripts/run_fig11_batch.sh
	@echo "Submitted."

fig11_sim:
	# Here we use num_trails = 20 for demonstration
	# In experiments we used 2000 trials.
	# Please change the parameters below accordingly to reproduce the plot.
	@echo "Running simulations for Figure 11..."
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m simulations.fig11_simulations --K 2 --num_trials 2
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m simulations.fig11_simulations --K 3 --num_trials 2
	@echo "Complete."


figure11:
	cd plotting && PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m plot_fig11
	@echo "Complete. Figure 11 saved in $(FIG_DIR)"

# Figure 12: Histogram for estimated K across different true K
fig12_sim_cluster:
	@echo "Submitting simulations to cluster."
	sbatch scripts/run_chooseK_varyK.sh
	@echo "Submitted."


N := 30
P := 2
DELTA := 6
K_LIST := 2 3 4
N_REP := 3

fig12_sim:
	# Here we use num_rep=3 for demonstration
	# In experiments we used 100 trials.
	# Please change the parameters below accordingly to reproduce the plot.
	@for K in $(K_LIST); do \
		for t in $$(seq 0 $(shell expr $(N_REP) - 1)); do \
			echo "K=$$K trial=$$t (n=$(N), p=$(P), delta=$(DELTA))"; \
			PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m simulations.Khat_varyK --K $$K --n $(N) --p $(P) --delta $(DELTA) --trial $$t; \
		done; \
	done

figure12:
	cd plotting && PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m plot_fig12
	@echo "Complete. Figure 12 saved in $(FIG_DIR)"
