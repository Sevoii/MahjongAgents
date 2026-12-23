"""What makes play fast on the GPU, independent of the model: the CUDA kernels' build (`build`), queued copies and
graph launches (`ops`), page-locked memory (`pinned`), a batch's copies on their way to the GPU (`stage`), CUDA graph
capture (`graphs`), a tick's micro-batches (`plan`) and the policy's runner (`runner`)."""
