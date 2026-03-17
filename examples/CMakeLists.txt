function(nabla_add_example NAME)
    add_executable(${NAME} ${NAME}.cpp)
    target_link_libraries(${NAME} PRIVATE nabla::nabla)
    target_compile_options(${NAME} PRIVATE ${NABLA_COMPILE_FLAGS})
endfunction()

nabla_add_example(basic_ops)
nabla_add_example(xor_network)
nabla_add_example(gpu_compute)
