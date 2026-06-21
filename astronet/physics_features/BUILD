package(default_visibility = ["//visibility:public"])

licenses(["notice"])  # Apache 2.0

py_library(
    name = "feature_config",
    srcs = ["feature_config.py"],
    srcs_version = "PY2AND3",
)

py_library(
    name = "feature_extractor",
    srcs = ["feature_extractor.py"],
    srcs_version = "PY2AND3",
    deps = [
        ":feature_config",
    ],
)

py_test(
    name = "test_feature_extractor",
    size = "small",
    srcs = ["test_feature_extractor.py"],
    srcs_version = "PY2AND3",
    deps = [
        ":feature_config",
        ":feature_extractor",
    ],
)

py_test(
    name = "test_integration",
    size = "small",
    srcs = ["test_integration.py"],
    srcs_version = "PY2AND3",
    deps = [
        ":feature_config",
        ":feature_extractor",
        "//astronet/astro_cnn_model:configurations",
        "//astronet/util:configdict",
    ],
)
