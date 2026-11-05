"""Explicit no-witness request failure for Ours; never catch engine/CUDA errors."""


class OursRequestRecovery:
    def prepare(self, row):
        self.request_failure = None
        return super().prepare(row)

    def _mark_no_witness(self, error):
        from dconstrain import NoAcceptingPathError

        if type(error) is not NoAcceptingPathError:
            raise error
        self.request_failure = dict(
            error_scope="request",
            error_code="ours_no_accepting_path",
            error=str(error),
            case_id=self.case_id,
            method="ours",
            termination="native convergence then explicit abort stop; never a legal sample",
        )

    def filter(self, tape, *args):
        from dconstrain import NoAcceptingPathError

        if self.request_failure is not None:
            return tape
        try:
            return super().filter(tape, *args)
        except NoAcceptingPathError as error:
            self._mark_no_witness(error)
            return tape

    def finalize(self, argmax, slots, converged, *args):
        from dconstrain import NoAcceptingPathError

        if self.request_failure is None:
            try:
                return super().finalize(argmax, slots, converged, *args)
            except NoAcceptingPathError as error:
                self._mark_no_witness(error)
        if self.block is None or not bool(converged[0]):
            return
        argmax[self.slot].fill_(self.settings["stop_token_ids"][0])
        self.stop = dict(
            denoising_steps=self.block.round_count,
            completed_token_ids=[self.settings["stop_token_ids"][0]] * self.settings["canvas_length"],
            request_failure=self.request_failure,
        )

    def finish_block(self):
        if self.request_failure is None:
            return super().finish_block()
        if self.block is not None:
            audit = self.block.collect()
            audit.update(
                policy="max_legal_commit",
                stopping=self.stop or {},
                commit_host_seconds=0.0,
                constraint_runtime_host_seconds=self.block.hook_host_seconds,
                request_failure=self.request_failure,
            )
            self.audits.append(audit)
            self.block = self.hook = self.stop = None
        return True  # Stops requesting a new canvas; no grammar commit occurred.

    def collect(self):
        result = super().collect()
        result["request_failure"] = self.request_failure
        return result
