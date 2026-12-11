import os

from bilby_pipe.job_creation.nodes import AnalysisNode

from dingo.pipe.utils import (
    configure_file_transfer,
    _strip_unwanted_submission_keys,
)


class SamplingNode(AnalysisNode):
    def __init__(self, inputs, generation_node, dag, config_file=None, retry_index=0):
        retry = 3 if inputs.osg else None
        super(AnalysisNode, self).__init__(inputs, retry=retry)
        self.dag = dag
        self.generation_node = generation_node
        self.request_cpus = inputs.request_cpus
        self.device = inputs.device

        data_label = generation_node.job_name
        base_name = data_label.replace("generation", "sampling")
        if retry_index:
            base_name += f"_retry{retry_index}"
        self.job_name = base_name
        self.label = self.job_name

        self.setup_arguments(add_ini=config_file is None,
                             add_command_line_args=config_file is None)
        if config_file is not None:
            self.arguments.argument_list.insert(0, config_file)


        # Add extra arguments for dingo
        self.arguments.add("label", self.label)
        self.arguments.add("event-data-file", generation_node.event_data_file)
        if inputs.sampling_seed is not None:
            self.arguments.add("sampling-seed", inputs.sampling_seed)

        self.extra_lines.extend(self._checkpoint_submit_lines())
        env_vars = []
        # if self.request_cpus > 1:
        #     env_vars.append("OMP_NUM_THREADS=1")
        if getattr(self, "disable_hdf5_locking", None):
            env_vars.append("USE_HDF5_FILE_LOCKING=FALSE")
        if env_vars:
            self.extra_lines.append(f"environment = \"{' '.join(env_vars)}\"")

        for req in inputs.sampling_requirements:
            self.requirements.append(req)

        if self.device == "cuda":
            self.extra_lines.append("request_gpus = 1")


        if self.inputs.transfer_files or self.inputs.osg:
            input_files_to_transfer = [
                str(generation_node.event_data_file),
                str(config_file or self.inputs.complete_ini_file),
            ]
            if self.inputs.osg:
                sites = (
                    self.inputs.gpu_desired_sites
                    if self.device == "cuda"
                    else self.inputs.cpu_desired_sites
                )
                if sites is not None:
                    self.extra_lines.append(f'MY.DESIRED_Sites = "{sites}"')
                self.requirements.append("IS_GLIDEIN=?=True")

            configure_file_transfer(
                self,
                input_files_to_transfer,
                network_files=(
                    (self.inputs.model, self.inputs.model_init)
                    if self.inputs.osg else ()
                ),
                include_container=self.inputs.osg,
                authenticate=False,
                require_osdf_auth=self.inputs.osg,
            )

            self.arguments.add("outdir", os.path.relpath(self.inputs.outdir))

        self.process_node()
        if generation_node.job.dag is dag.pycondor_dag:
            self.job.add_parent(generation_node.job)

        if self.inputs.simple_submission:
            _strip_unwanted_submission_keys(self.job)

    @property
    def environment(self):
        env = super().environment.copy()
        if self.device == "cpu":
            # Match CPU inference threads to the scheduler allocation.
            env["OMP_NUM_THREADS"] = str(self.request_cpus)
            env["MKL_NUM_THREADS"] = str(self.request_cpus)
        return env

    @property
    def executable(self):
        return self._get_executable_path("dingo_pipe_sampling")

    @property
    def samples_file(self):
        # TODO: Maybe remove -- not needed.
        return os.path.join(
            self.inputs.result_directory, self.label + ".hdf5"
        )

    @property
    def result_file(self):
        return self.samples_file
