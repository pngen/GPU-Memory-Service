add_executable(gms gms.cpp)
target_link_libraries(gms PRIVATE GPUMemoryService gms_warnings)
target_include_directories(gms PRIVATE ${PROJECT_SOURCE_DIR})
