from setuptools import setup

package_name = "snu_taxi_sampling_planner"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    author="junhakim308, Yong-m",
    maintainer="junhakim308",
    description="Rule-based sampling local planner (Frenet lattice) for the SNU Taxi stack",
    license="MIT",
    tests_require=["pytest"],
    entry_points={"console_scripts": [
        "sampling_planner_node = snu_taxi_sampling_planner.node:main"]},
)
