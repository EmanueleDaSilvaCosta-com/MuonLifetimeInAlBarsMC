#include <iostream>
#include <random>
#include <vector>
#include <string>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <cmath>

#include "binaryFiles.hpp"

int main(int argc, char* argv[]) {
    // ----- cmd line args -----
    if (argc != 6) {
        std::cerr << "Usage: " << argv[0]
                  << " <no_channels> <entries> <tau> <no_spectra> <output_dir>" << std::endl;
        return 1;
    }
    
    const int no_channels = std::atoi(argv[1]);
    const long long entries = std::atoll(argv[2]);
    const double tau = std::atof(argv[3]);
    const int no_spectra = std::atoi(argv[4]);
    const std::filesystem::path out_dir = argv[5];

    if (no_channels <= 0 || tau <= 0 || entries <= 0 || no_spectra <= 0) {
        std::cerr << "Error: no_channels, tau, entries and no_spectra must be positive values." << std::endl;
        return 1;
    }

    // Create output directory if it doesn't exist
    std::filesystem::create_directories(out_dir);
    
    // Random number generation setup
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<double> dist(0.0, static_cast<double>(no_channels));

    std::vector<uint32_t> spectrum(no_channels);

    // Generate and write spectra to binary files
    for (int i = 0; i < no_spectra; i++) {
        std::fill(spectrum.begin(), spectrum.end(), 0u); // Reset the spectrum

        // Generate entries based on the exponential distribution
        for (long long j = 0; j < entries; j++) {
            double val = static_cast<int>(-tau * std::log(1.0 - dist(gen) / no_channels));
            if (val >= no_channels) val = no_channels - 1; // Ensure val is within bounds
            spectrum[val]++;
        }

        std::string filename = (out_dir / ("spectrum" + std::to_string(i) + ".bin")).string();
        if (!fileWriteBinary(spectrum, filename)) return 1;
    }

    std::cout << "Done: " << no_spectra << " spectra written in '" << out_dir.string() << "'." << std::endl;
    return 0;
}