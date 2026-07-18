const getPrediction = async (data) => {
    const url = process.env.API_URL || 'http://localhost:8080/predict';
    try {
        const response = await fetch(url, {
            method: 'POST',
            body: JSON.stringify(data)
        });

        if (!response.ok) {
            console.error('API request failed with status:', response.status);
            return { error: 'Failed to fetch prediction' };
        }

        return await response.json();
    } catch (error) {
        console.error('API request encountered an error');
        return { error: 'An error occurred during the request' };
    }
};
