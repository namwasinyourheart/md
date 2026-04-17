import triton_python_backend_utils as pb_utils

class TritonPythonModel:

    def initialize(self, args):
        pass

    def execute(self, requests):
        responses = []

        for request in requests:
            input_tensor = pb_utils.get_input_tensor_by_name(request, "INPUT")
            input_array = input_tensor.as_numpy()

            # simple "hello world" logic: add 1
            output_array = input_array + 1

            output_tensor = pb_utils.Tensor("OUTPUT", output_array)

            responses.append(
                pb_utils.InferenceResponse(output_tensors=[output_tensor])
            )

        return responses

    def finalize(self):
        pass