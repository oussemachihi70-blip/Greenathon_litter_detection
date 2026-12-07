idf_component_register(
    SRCS "app_main.cpp"
    INCLUDE_DIRS "." "../model"
    EMBED_FILES "../model/coastal_seg.espdl" "../model/test_image.rgb")
